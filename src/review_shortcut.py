"""Rating shortcut for user–business pairs already in the training data."""

from contextlib import closing
import sqlite3

LATEST_REVIEW_WEIGHT = 0.8


def shortcut_ratings(database, targets):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = dict(db.execute('SELECT user_id, user_id_num FROM users'))
        businesses = dict(db.execute('SELECT business_id, business_id_num FROM businesses'))
        wanted = {(users[u], businesses[b]): (u, b) for u, b in targets if u in users and b in businesses}
        reviews = {}
        for user, business, stars in db.execute('SELECT user_id_num, business_id_num, stars FROM train_review ORDER BY review_id_num DESC'):
            pair = wanted.get((user, business))
            if pair is not None:
                reviews.setdefault(pair, []).append(stars)
        return {pair: (values[0] if len(values) == 1 else
                       LATEST_REVIEW_WEIGHT * values[0] +
                       (1 - LATEST_REVIEW_WEIGHT) * sum(values[1:]) / len(values[1:]))
                for pair, values in reviews.items()}
