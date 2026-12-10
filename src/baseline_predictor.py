"""User-mean and business-star baseline shared by rating experiments."""

from contextlib import closing
import sqlite3


def training_means(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        users = dict(db.execute('''SELECT u.user_id, AVG(r.stars)
            FROM train_review r JOIN users u ON r.user_id_num=u.user_id_num GROUP BY u.user_id'''))
        businesses = dict(db.execute('''SELECT b.business_id, AVG(r.stars)
            FROM train_review r JOIN businesses b ON r.business_id_num=b.business_id_num GROUP BY b.business_id'''))
        business_stars = dict(db.execute('SELECT business_id, stars FROM businesses WHERE stars IS NOT NULL'))
        global_mean = db.execute('SELECT AVG(stars) FROM train_review').fetchone()[0]
    if global_mean is None:
        raise ValueError('training reviews are empty')
    return users, businesses, business_stars, global_mean


def predict(targets, users, businesses, business_stars, global_mean):
    predictions = []
    for row in targets:
        user, business = row['user_id'], row['business_id']
        if user in users and business in business_stars:
            rating, method = 0.75 * users[user] + 0.25 * business_stars[business], 'blend'
        elif user in users:
            rating, method = users[user], 'user_mean'
        elif business in business_stars:
            rating, method = business_stars[business], 'business_stars'
        elif business in businesses:
            rating, method = businesses[business], 'business_mean'
        else:
            rating, method = global_mean, 'global_mean'
        predictions.append({'user_id': user, 'business_id': business, 'stars': rating, 'method': method})
    return predictions
