
## **RESULTS INTERPRETATION (COLLAPSE?)**

| Mode | Recon loss | Total KL (nats) | Active dims |
|---|---|---|---|
| baseline | 87.08 | 33.25 | 32/32 |
| anneal | 87.24 | 34.21 | 32/32 |
| freebits | 86.67 | 33.27 | 32/32 |

**1. No posterior collapse in any run.** 

Collapse would look like many dimensions with KL close to 0. Instead, all 32 dimensions stay active in all three runs. Final KL per dimension goes from about 0.4 to 2.7 nats, with an average near 1 nat (33 nats / 32 dims). In the baseline, total KL is already about 31 nats after epoch 1 and never falls, so the latent code is used from the start. The 0.01-nat "active" threshold is very lenient, so the stronger evidence is that the smallest KL is about 0.4 nats. Information is uneven: a few dimensions carry 2 to 2.7 nats (baseline dims 0, 16, 17, 23), while many sit at 0.5 to 1 nat. They are weakly used, but not dead.

**2. Why collapse probably did not happen?** 

The decoder is small and predicts every pixel independently, so it cannot model the image without help from z. Reconstruction loss fell from 117 to 87 while KL stayed near 33, so the cheapest way to improve reconstructions was to use the latent code. Collapse usually appears when the decoder is strong enough to model the data alone (for example, autoregressive decoders).

**3. KL annealing.** 

With β near 0, the model spent a lot of KL early (80 nats at epoch 1) and reconstructed better (100 vs 117 for the baseline). As β rose, KL fell (38.6 at β = 1, 34.2 at the end) and landed where the baseline did (87.24 vs 87.08 reconstruction). Annealing changed which dimensions carry the most information (peaks at dims 11, 23, 29 instead of 0, 16, 23) but not how much information the code holds overall. It protects against early collapse, but there was nothing to protect against here.

**4. Free bits.** With λ = 0.5 the guaranteed minimum is 32 × 0.5 = 16 nats in total, and the model already used about 33. So the constraint barely binds: only about 3 baseline dimensions were below 0.5 nats. 

**5. Reconstructions and samples.** Reconstructions keep the garment type and silhouette but blur fine details (the logo and the shirt patterns). Random samples from N(0, I) look like recognizable shirts, trousers, shoes and bags in all three runs, but they are blurry, and some are blobby mixtures. This is likely due to the pixel-wise Bernoulli decoder averaging its uncertainty, plus an aggregate posterior that does not perfectly fill the prior. We see no clear quality difference between the modes. All images can be found on folder `random_samples`.
