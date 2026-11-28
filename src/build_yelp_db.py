#!/usr/bin/env python3
"""Build the project SQLite database from the training split and provided metadata."""

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys
import tempfile


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
ROOT = Path(__file__).resolve().parents[1]


MISSING = -128


TIME_PATTERN = re.compile(r"^(\d{1,2}):(\d{1,2})-(\d{1,2}):(\d{1,2})$")


def records(path, digest):
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            digest.update(line)
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield line_number, record


def parse_value(value):
    # Yelp stores many values as Python literals inside JSON strings.
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    return value


def flatten_attributes(attributes):
    if attributes is None:
        return {}
    if not isinstance(attributes, dict):
        raise ValueError("attributes must be an object or null")
    flattened = {}

    def visit(path, value):
        value = parse_value(value)
        if isinstance(value, dict):
            for key, subvalue in value.items():
                if not isinstance(key, str) or '.' in key:
                    raise ValueError(f"invalid nested attribute name: {key!r}")
                visit(path + '.' + key, subvalue)
        else:
            if value is not None and not isinstance(value, (bool, int, float, str)):
                raise ValueError(f"unsupported value for {path}: {value!r}")
            if path in flattened:
                raise ValueError(f"duplicate flattened attribute: {path}")
            flattened[path] = value

    for key, value in attributes.items():
        if not isinstance(key, str) or '.' in key:
            raise ValueError(f"invalid attribute name: {key!r}")
        visit(key, value)
    return flattened


def value_key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def encode_hours(hours):
    if hours is None:
        hours = {}
    if not isinstance(hours, dict):
        raise ValueError("hours must be an object or null")
    unexpected = set(hours) - set(DAYS)
    if unexpected:
        raise ValueError(f"unexpected days: {sorted(unexpected)!r}")
    output = bytearray()
    for day in DAYS:
        if day not in hours or hours[day] is None:
            output.extend((255, 255))
            continue
        value = hours[day]
        match = TIME_PATTERN.fullmatch(value) if isinstance(value, str) else None
        if not match:
            raise ValueError(f"invalid hours for {day}: {value!r}")
        start_h, start_m, end_h, end_m = map(int, match.groups())
        if start_h > 23 or end_h > 23 or start_m > 59 or end_m > 59:
            raise ValueError(f"invalid hours for {day}: {value!r}")
        output.extend((start_h * 2 + start_m // 30, end_h * 2 + end_m // 30))
    output.extend((0, 0))
    return bytes(output)


def scan_businesses(path):
    ids = {}
    values = {}
    populated = set()
    digest = hashlib.sha256()
    for line_number, record in records(path, digest):
        business_id = record.get('business_id')
        if not isinstance(business_id, str) or not business_id:
            raise ValueError(f"{path}:{line_number}: missing or invalid business_id")
        if business_id in ids:
            raise ValueError(f"duplicate business_id {business_id!r} on lines {ids[business_id]} and {line_number}")
        ids[business_id] = line_number
        try:
            for name, value in flatten_attributes(record.get('attributes')).items():
                domain = values.setdefault(name, set())
                if value is not None:
                    populated.add(name)
                if value is not None and not isinstance(value, bool):
                    domain.add(value_key(value))
            encode_hours(record.get('hours'))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not ids:
        raise ValueError("input contains no businesses")
    parents = {name for name in values if any(other.startswith(name + '.') for other in values)}
    if parents & populated:
        raise ValueError(f"attributes cannot be both scalar and nested: {sorted(parents & populated)!r}")
    names = sorted(set(values) - parents)
    codes = {}
    for name in names:
        domain = sorted(values[name])
        if len(domain) > 126:
            raise ValueError(f"attribute {name!r} has {len(domain)} non-boolean values; int8 supports at most 126")
        codes[name] = {value: code for code, value in enumerate(domain, 2)}
    return names, codes, len(ids), digest.digest()


def build_businesses_into(connection, source):
    """Add this dataset's tables to an existing SQLite connection."""
    names, codes, count, input_digest = scan_businesses(source)
    connection.executescript('''
        CREATE TABLE businesses (
            business_id TEXT PRIMARY KEY NOT NULL,
            business_id_num INTEGER NOT NULL UNIQUE,
            name TEXT, address TEXT, city TEXT, state TEXT, postal_code TEXT,
            lat REAL, long REAL, stars REAL, review_count INTEGER,
            is_open INTEGER CHECK (is_open IN (0, 1) OR is_open IS NULL),
            attributes BLOB NOT NULL, categories TEXT, hours BLOB NOT NULL CHECK (length(hours) = 16)
        );
        CREATE TABLE attribute_dimensions (
            position INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE
        );
        CREATE TABLE attribute_values (
            position INTEGER NOT NULL REFERENCES attribute_dimensions(position),
            code INTEGER NOT NULL, value_json TEXT NOT NULL,
            PRIMARY KEY (position, code)
        );
    ''')
    for position, name in enumerate(names):
        connection.execute('INSERT INTO attribute_dimensions VALUES (?, ?)', (position, name))
        connection.executemany('INSERT INTO attribute_values VALUES (?, ?, ?)',
            ((position, code, value) for value, code in codes[name].items()))
    digest = hashlib.sha256()
    inserted = 0
    for line_number, record in records(source, digest):
        try:
            flattened = flatten_attributes(record.get('attributes'))
            vector = []
            for name in names:
                value = flattened.get(name)
                if value is None:
                    vector.append(MISSING)
                elif isinstance(value, bool):
                    vector.append(int(value))
                else:
                    vector.append(codes[name][value_key(value)])
            hours = encode_hours(record.get('hours'))
            connection.execute('INSERT INTO businesses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', (
                record['business_id'], inserted, record.get('name'), record.get('address'),
                record.get('city'), record.get('state'), record.get('postal_code'),
                record.get('latitude'), record.get('longitude'), record.get('stars'),
                record.get('review_count'), record.get('is_open'),
                struct.pack(f'{len(vector)}b', *vector), record.get('categories'), hours))
        except (ValueError, KeyError, sqlite3.Error, TypeError) as exc:
            raise ValueError(f"{source}:{line_number}: {exc}") from exc
        inserted += 1
    if inserted != count or digest.digest() != input_digest:
        raise ValueError('input changed while building the database')
    connection.commit()
    return count, len(names)


COMPLIMENTS = (
    'compliment_hot', 'compliment_more', 'compliment_profile', 'compliment_cute',
    'compliment_list', 'compliment_note', 'compliment_plain', 'compliment_cool',
    'compliment_funny', 'compliment_writer', 'compliment_photos',
)


FEATURES = (
    'review_count', 'yelping_since_year_offset_2000', 'yelping_since_month',
    'yelping_since_day', 'yelping_since_hour', 'yelping_since_minute',
    'yelping_since_second', 'useful', 'funny', 'cool', 'friend_count', 'fans',
    'average_stars', *COMPLIMENTS,
)


def get_friends(record):
    value = record.get('friends')
    if value is None or value in ('', 'None'):
        return []
    if not isinstance(value, str):
        raise ValueError('friends must be a comma-separated string or null')
    friends = [friend.strip() for friend in value.split(',')]
    if any(not friend for friend in friends):
        raise ValueError('friends contains an empty ID')
    if len(friends) != len(set(friends)):
        raise ValueError('friends contains a duplicate ID')
    return friends


def bfloat16(value):
    """Encode a finite value as little-endian bfloat16, rounding ties to even."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'expected a finite numeric value, got {value!r}')
    try:
        bits = struct.unpack('<I', struct.pack('<f', value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f'value outside float32 range: {value!r}') from exc
    # Round the low 16 bits of the binary32 representation, ties to even.
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    if rounded & 0x7f80 == 0x7f80:
        raise ValueError(f'value outside finite bfloat16 range: {value!r}')
    return struct.pack('<H', rounded)


def feature_blob(record, friend_count):
    raw_time = record['yelping_since']
    if not isinstance(raw_time, str):
        raise ValueError('yelping_since must be a date or datetime string')
    try:
        timestamp = dt.datetime.fromisoformat(raw_time)
    except ValueError as exc:
        raise ValueError(f'invalid yelping_since: {raw_time!r}') from exc
    if timestamp.tzinfo is not None or timestamp.microsecond:
        raise ValueError('yelping_since must be timezone-naive with whole seconds')
    year_offset = timestamp.year - 2000
    # BF16 represents every integer through 256 exactly; preserve the date.
    if abs(year_offset) > 256:
        raise ValueError('yelping_since year is outside the exact encoding range')
    values = (record['review_count'], year_offset, timestamp.month, timestamp.day,
              timestamp.hour, timestamp.minute, timestamp.second, record['useful'],
              record['funny'], record['cool'], friend_count, record['fans'],
              record['average_stars'], *(record[name] for name in COMPLIMENTS))
    return b''.join(bfloat16(value) for value in values)


def scan_users(path):
    ids = {}
    digest = hashlib.sha256()
    for line_number, record in records(path, digest):
        user_id = record.get('user_id')
        if not isinstance(user_id, str) or not user_id:
            raise ValueError(f'{path}:{line_number}: missing or invalid user_id')
        if user_id in ids:
            raise ValueError(f'{path}:{line_number}: duplicate user_id {user_id!r} (first on line {ids[user_id] + 1})')
        ids[user_id] = len(ids)
    if not ids:
        raise ValueError('input contains no users')
    return ids, digest.digest()


def check_input(digest, expected, seen, expected_count):
    if digest.digest() != expected or seen != expected_count:
        raise ValueError('input changed while building the database')


def build_users_into(connection, source):
    """Add this dataset's tables to an existing SQLite connection."""
    ids, checksum = scan_users(source)
    connection.executescript('''
        CREATE TABLE users (
            user_id TEXT NOT NULL UNIQUE,
            user_id_num INTEGER PRIMARY KEY,
            features BLOB NOT NULL CHECK (length(features) = 48),
            average_stars REAL NOT NULL,
            friend_count INTEGER NOT NULL CHECK (friend_count >= 0),
            elite TEXT
        );
        CREATE TABLE user_friends (
            user_id_num INTEGER NOT NULL REFERENCES users(user_id_num),
            friend_id_num INTEGER NOT NULL REFERENCES users(user_id_num),
            PRIMARY KEY (user_id_num, friend_id_num)
        ) WITHOUT ROWID;
    ''')
    digest = hashlib.sha256()
    seen = 0
    connection.execute('BEGIN')
    for line_number, record in records(source, digest):
        try:
            friends = get_friends(record)
            user_id = record['user_id']
            if ids[user_id] != seen:
                raise ValueError('user order changed during build')
            average_stars = record['average_stars']
            if isinstance(average_stars, bool) or not isinstance(average_stars, (int, float)) or not math.isfinite(average_stars):
                raise ValueError('average_stars must be a finite number')
            elite = record.get('elite')
            if elite is not None and not isinstance(elite, str):
                raise ValueError('elite must be a string or null')
            connection.execute('INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)', (
                user_id, seen, feature_blob(record, len(friends)), average_stars, len(friends), elite))
        except (KeyError, ValueError, TypeError, sqlite3.Error) as exc:
            raise ValueError(f'{source}:{line_number}: {exc}') from exc
        seen += 1
    check_input(digest, checksum, seen, len(ids))
    connection.commit()
    digest = hashlib.sha256()
    seen = edges = excluded = 0
    connection.execute('BEGIN')
    for line_number, record in records(source, digest):
        try:
            user_num = ids[record['user_id']]
            friends = get_friends(record)
            matched = [(user_num, ids[friend]) for friend in friends if friend in ids]
            connection.executemany('INSERT INTO user_friends VALUES (?, ?)', matched)
            edges += len(matched)
            excluded += len(friends) - len(matched)
        except (KeyError, ValueError, sqlite3.Error) as exc:
            raise ValueError(f'{source}:{line_number}: {exc}') from exc
        seen += 1
    check_input(digest, checksum, seen, len(ids))
    connection.commit()
    return len(ids), edges, excluded


def build_reviews_into(connection, source):
    """Add reviews to a database that already contains users and businesses."""
    users = dict(connection.execute('SELECT user_id, user_id_num FROM users'))
    businesses = {business_id: (number, is_open) for business_id, number, is_open in
                  connection.execute('SELECT business_id, business_id_num, is_open FROM businesses')}
    connection.execute('''CREATE TABLE train_review (
        review_id_num INTEGER PRIMARY KEY,
        user_id_num INTEGER NOT NULL REFERENCES users(user_id_num),
        business_id_num INTEGER NOT NULL REFERENCES businesses(business_id_num),
        stars INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
        votes BLOB NOT NULL CHECK (length(votes) = 3),
        vote_overflow TEXT,
        text TEXT NOT NULL,
        date TEXT NOT NULL,
        is_open INTEGER CHECK (is_open IN (0, 1) OR is_open IS NULL)
    )''')
    seen = set()
    digest = hashlib.sha256()
    count = overflow_rows = 0
    for line_number, record in records(source, digest):
        try:
            review_id = record['review_id']
            if not isinstance(review_id, str) or not review_id:
                raise ValueError('review_id must be a nonempty string')
            if review_id in seen:
                raise ValueError(f'duplicate review_id {review_id!r}')
            seen.add(review_id)
            user_id = record['user_id']
            business_id = record['business_id']
            if user_id not in users:
                raise ValueError(f'unknown user_id {user_id!r}')
            if business_id not in businesses:
                raise ValueError(f'unknown business_id {business_id!r}')
            business_num, is_open = businesses[business_id]
            stars = record['stars']
            if isinstance(stars, bool) or not isinstance(stars, (int, float)) or stars not in (1, 2, 3, 4, 5):
                raise ValueError(f'invalid stars: {stars!r}')
            vector, overflow = [], {}
            for name in ('useful', 'funny', 'cool'):
                value = record[name]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f'{name} must be a nonnegative integer')
                if value > 127:
                    vector.append(-128)
                    overflow[name] = value
                else:
                    vector.append(value)
            text, date = record['text'], record['date']
            if not isinstance(text, str) or not isinstance(date, str):
                raise ValueError('text and date must be strings')
            try:
                dt.datetime.fromisoformat(date)
            except ValueError as exc:
                raise ValueError(f'invalid review date: {date!r}') from exc
            connection.execute('INSERT INTO train_review VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', (
                count, users[user_id], business_num, int(stars), struct.pack('3b', *vector),
                json.dumps(overflow, separators=(',', ':')) if overflow else None, text, date, is_open))
            overflow_rows += bool(overflow)
            count += 1
        except (KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            raise ValueError(f'{source}:{line_number}: {exc}') from exc
    if not count:
        raise ValueError('input contains no reviews')
    connection.execute('CREATE INDEX train_review_is_open_idx ON train_review(is_open)')
    connection.execute('CREATE INDEX train_review_business_idx ON train_review(business_id_num)')
    connection.execute('''CREATE TRIGGER train_review_validate_insert
        BEFORE INSERT ON train_review
        WHEN NEW.is_open IS NOT (SELECT is_open FROM businesses WHERE business_id_num = NEW.business_id_num)
        BEGIN SELECT RAISE(ABORT, 'review is_open must match its business'); END''')
    connection.execute('''CREATE TRIGGER train_review_validate_update
        BEFORE UPDATE OF is_open, business_id_num ON train_review
        WHEN NEW.is_open IS NOT (SELECT is_open FROM businesses WHERE business_id_num = NEW.business_id_num)
        BEGIN SELECT RAISE(ABORT, 'review is_open must match its business'); END''')
    connection.execute('''CREATE TRIGGER business_sync_review_is_open
        AFTER UPDATE OF is_open ON businesses
        WHEN OLD.is_open IS NOT NEW.is_open
        BEGIN UPDATE train_review SET is_open = NEW.is_open WHERE business_id_num = NEW.business_id_num; END''')
    return count, overflow_rows


def create_database(business_source, user_source, review_source, destination):
    if destination.exists():
        raise FileExistsError(f'output already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{destination.name}.', suffix='.tmp', dir=destination.parent)
    os.close(fd)
    connection = None
    try:
        connection = sqlite3.connect(temporary)
        connection.execute('PRAGMA foreign_keys = ON')
        businesses, dimensions = build_businesses_into(connection, business_source)
        users, friendships, excluded = build_users_into(connection, user_source)
        connection.execute('BEGIN IMMEDIATE')
        reviews, overflow_rows = build_reviews_into(connection, review_source)
        connection.commit()
        connection.close()
        connection = None
        # Publish only after both builds succeed, without replacing existing files.
        os.link(temporary, destination)
    finally:
        if connection is not None:
            connection.close()
        os.unlink(temporary)
    return businesses, dimensions, users, friendships, excluded, reviews, overflow_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--business', type=Path, default=ROOT / 'data/business.json', help='business JSON input')
    parser.add_argument('--users', type=Path, default=ROOT / 'data/user.json', help='user JSON input')
    parser.add_argument('--reviews', type=Path, default=ROOT / 'tmp/data/train_split/train_review.jsonl',
                        help='training review split')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/sqlite/yelp.sqlite3', help='output database')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'tmp/sqlite').resolve()):
        parser.error('output must be inside tmp/sqlite')
    try:
        businesses, dimensions, users, friendships, excluded, reviews, overflow_rows = create_database(
            args.business, args.users, args.reviews, args.output)
        print(f'Created {args.output}: {businesses} businesses, {dimensions} attribute dimensions, '
              f'{users} users, {friendships} in-dataset friendships, {excluded} external friend references excluded, '
              f'{reviews} reviews ({overflow_rows} rows with vote overflows)')
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
