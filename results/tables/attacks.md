| run                      | method   | goal          |   eps_255 |   n |   success_rate |   success_before_png |    l2 |   linf_255 |   psnr |   ssim |   lpips |
|:-------------------------|:---------|:--------------|----------:|----:|---------------:|---------------------:|------:|-----------:|-------:|-------:|--------:|
| clover_cw_species        | cw       | species       |     nan   |  40 |          0.1   |                    1 | 0.167 |        4   | 69.277 |  1     |   0     |
| clover_pgd_species       | pgd      | species       |       0.5 |  40 |          0.3   |                    1 | 0.601 |        1   | 57.366 |  1     |   0     |
| clover_pgd_species       | pgd      | species       |       1   |  40 |          1     |                    1 | 1.229 |        1   | 51.147 |  0.998 |   0     |
| clover_pgd_species       | pgd      | species       |       2   |  40 |          1     |                    1 | 2.129 |        2   | 46.374 |  0.995 |   0.001 |
| clover_pgd_species       | pgd      | species       |       4   |  40 |          1     |                    1 | 4.233 |        4   | 40.403 |  0.982 |   0.003 |
| clover_pgd_species       | pgd      | species       |       8   |  40 |          1     |                    1 | 8.385 |        8   | 34.466 |  0.935 |   0.019 |
| full_cw_escape-class_k5  | cw       | escape:class  |     nan   | 200 |          0.665 |                    1 | 0.463 |        6   | 59.622 |  1     |   0     |
| full_cw_escape-family    | cw       | escape:family |     nan   | 200 |          0.11  |                    1 | 0.267 |        4   | 64.417 |  1     |   0     |
| full_cw_escape-family_k5 | cw       | escape:family |     nan   | 200 |          0.79  |                    1 | 0.367 |        5.5 | 61.635 |  1     |   0     |
| full_cw_escape-genus_k5  | cw       | escape:genus  |     nan   | 200 |          0.84  |                    1 | 0.351 |        5   | 62.02  |  1     |   0     |
| full_cw_escape-order_k5  | cw       | escape:order  |     nan   | 200 |          0.795 |                    1 | 0.376 |        6   | 61.434 |  1     |   0     |
| full_cw_species          | cw       | species       |     nan   | 200 |          0.075 |                    1 | 0.206 |        4   | 66.658 |  1     |   0     |
| full_cw_species_k5       | cw       | species       |     nan   | 379 |          0.855 |                    1 | 0.34  |        5   | 62.306 |  1     |   0     |
| full_cw_within-genus_k5  | cw       | within:genus  |     nan   | 173 |          0.769 |                    1 | 0.397 |        6   | 60.963 |  1     |   0     |