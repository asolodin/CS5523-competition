# Training database

Run `python3 src/build_yelp_db.py` from the project root after creating the training split. The default output is `tmp/sqlite/yelp.sqlite3`; it must not already exist. The script creates missing output directories and publishes the database only after a successful build.

The database contains:

- `businesses`: original identifiers and business fields, a signed int8 attribute vector, and a 16-byte hours encoding. Numeric IDs follow business input order.
- `attribute_dimensions` and `attribute_values`: attribute-vector positions and categorical value codes. Missing attributes use -128; booleans use 0 and 1; other values use codes starting at 2.
- `users`: original and numeric identifiers, a 24-value bfloat16 feature vector, average stars, friend count, and elite status. Numeric IDs follow user input order.
- `user_friends`: directed user-to-friend mappings where both users occur in the provided user data.
- `train_review`: reviews from the training split, with numeric user and business IDs, integer stars, text, date, and the business's `is_open` value. The three-byte vote vector stores useful, funny and cool counts; values above 127 are preserved in `vote_overflow`.

Review numeric IDs start at zero and follow the order of reviews in the split. They therefore preserve relative file order, but differ from IDs assigned before splitting. `is_open` is kept in sync when the business row changes. SQLite foreign-key enforcement must be enabled on each connection.

Business and user metadata are copied from the provided files. Their aggregate fields, including star averages and review counts, are not recomputed from the split and may reflect reviews outside it. Consider their provenance before using them as training features.
