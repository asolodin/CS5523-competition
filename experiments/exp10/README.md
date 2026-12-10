# EXP10: user–business pair vectors

The optional clustering method uses [E-means](https://e-means.github.io/#citing-this-work), Bessa et al., 2026.

```mermaid
flowchart LR
    U[User features · 36] --> P[Concatenate]
    B[Business features · 1,416] --> P
    I[User ID vector · 256 + bias] --> P
    J[Business ID vector · 256 + bias] --> P
    P --> A[Dense · 512 · ReLU]
    A --> C[Dense · 256 · ReLU]
    C --> Z[Pair vector · 256]
    Z --> H[Dense · 128 · ReLU]
    H --> R[Rating head · 1]
```

The shared input vectors contain user metadata, one-hot business attributes, category indicators, and user and business rating histories. Histories exclude the target pair. During training, each ID vector and its bias are independently masked with probability 0.3. The ID vectors, pair encoder, and rating head are initialized randomly and trained together.

$$
L=\operatorname{MSE}(\hat r,r)+0.1\left[-\frac{1}{N}\sum_i\sum_{j\ne i}p_{ij}\log q_{ij}\right],\quad
p_{ij}\propto e^{-|r_i-r_j|},\quad q_{ij}\propto e^{\cos(z_i,z_j)/0.1}.
$$

Training uses 20 epochs, batch size 1,024, and Adam learning rate 0.001. The rating head produces the prediction.

| Validation method | Pairs | RMSE | RMSE_125 |
|---|---:|---:|---:|
| Rating head | 31,492 | 0.920868 | 1.057406 |
