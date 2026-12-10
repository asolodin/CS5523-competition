# EXP3: MLP rating prediction

```mermaid
flowchart LR
    U[User vector<br/>36 values] --> C[Concatenate<br/>1,454 values]
    B[Business vector<br/>1,418 values] --> C
    C --> H1[Dense · 256<br/>ReLU]
    H1 --> H2[Dense · 128<br/>ReLU]
    H2 --> H3[Dense · 64<br/>ReLU]
    H3 --> R[Predicted rating<br/>1 value]
```

Training uses the validation-matched split and batch RMSE for 20 epochs, with Adam, batch size 512 and learning rate 0.003. Predictions are not rounded.

### User vector

The first 24 values are user metadata decoded from bfloat16. The remaining 12 describe the user's training-review history.

| Field | Description |
|---|---|
| `review_count` | Number of reviews. |
| `yelping_since_year_offset_2000` | Account start year minus 2000. |
| `yelping_since_month` | Account start month. |
| `yelping_since_day` | Account start day of month. |
| `yelping_since_hour` | Account start hour. |
| `yelping_since_minute` | Account start minute. |
| `yelping_since_second` | Account start second. |
| `useful` | Useful votes received. |
| `funny` | Funny votes received. |
| `cool` | Cool votes received. |
| `friend_count` | Number of friends listed for the user. |
| `fans` | Number of fans. |
| `average_stars` | Average user rating. |
| `compliment_hot` | Number of hot compliments. |
| `compliment_more` | Number of more compliments. |
| `compliment_profile` | Number of profile compliments. |
| `compliment_cute` | Number of cute compliments. |
| `compliment_list` | Number of list compliments. |
| `compliment_note` | Number of note compliments. |
| `compliment_plain` | Number of plain compliments. |
| `compliment_cool` | Number of cool compliments. |
| `compliment_funny` | Number of funny compliments. |
| `compliment_writer` | Number of writer compliments. |
| `compliment_photos` | Number of photo compliments. |
| `history.count` | Number of reviews in the user's history. |
| `history.mean` | Mean rating in the history. |
| `history.std` | Population standard deviation of ratings. |
| `history.fraction_1` | Fraction of ratings that are 1 star. |
| `history.fraction_2` | Fraction of ratings that are 2 stars. |
| `history.fraction_3` | Fraction of ratings that are 3 stars. |
| `history.fraction_4` | Fraction of ratings that are 4 stars. |
| `history.fraction_5` | Fraction of ratings that are 5 stars. |
| `history.recent_count` | Number of reviews among the most recent 10. |
| `history.recent_mean` | Mean rating among the most recent 10 reviews. |
| `history.recent_negative_fraction` | Fraction of the most recent 10 reviews rated 1 or 2 stars. |
| `history.recent_minus_mean` | Recent mean minus the full-history mean. |

### Business vector

| Field | Dimensions | Description |
|---|---:|---|
| Attribute indicators | 250 | One indicator for each observed value code of each of the 81 attributes, including missing. Exactly one indicator is set per attribute. Attributes follow database order and codes are sorted within each attribute. |
| Category indicators | 1,154 | One indicator per category, set to 1 when present. Categories are ordered by name. |
| `history.count` | 1 | Number of reviews in the business's history. |
| `history.mean` | 1 | Mean rating in the history. |
| `history.std` | 1 | Population standard deviation of ratings. |
| `history.fraction_1` | 1 | Fraction of ratings that are 1 star. |
| `history.fraction_2` | 1 | Fraction of ratings that are 2 stars. |
| `history.fraction_3` | 1 | Fraction of ratings that are 3 stars. |
| `history.fraction_4` | 1 | Fraction of ratings that are 4 stars. |
| `history.fraction_5` | 1 | Fraction of ratings that are 5 stars. |
| `history.recent_count` | 1 | Number of reviews among the most recent 10. |
| `history.recent_mean` | 1 | Mean rating among the most recent 10 reviews. |
| `history.recent_negative_fraction` | 1 | Fraction of the most recent 10 reviews rated 1 or 2 stars. |
| `history.recent_minus_mean` | 1 | Recent mean minus the full-history mean. |
| `business_stars` | 1 | Business star rating, or 0 when missing. |
| `business_stars_missing` | 1 | 1 when the star rating is missing, otherwise 0. |

Training and evaluation histories use all available training reviews, excluding every review of the target user–business pair. Recent statistics use the latest 10 eligible reviews by date, with review ID breaking ties. Empty history produces zeroes before normalization.

The user metadata, history features, business stars, and missing indicator are standardized per column using training-review means $m$ and population standard deviations $s$.

$$
x_{\text{standardized}} = \frac{x-m}{s}, \qquad s=1\ \text{for constant columns}.
$$

Attribute and category indicators remain 0 or 1. The user features and business stars may reflect reviews outside the training split. The cache metadata records feature names and category and attribute ordering. The model checkpoint stores that metadata and the normalization values.

| Dataset | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Validation | 31,492 | 0.722742 | 0.943125 |
