# Leaderboard (within-family mean Spearman rho with test error; regret in test-error points)

| # | measure | type | within rho | within regret | tasks | families | cross-family rho | cross regret |
|---|---|---|---|---|---|---|---|---|
| 1 | `oob_err` | resampling | 0.834 | 0.48 | 49 | 1 |  |  |
| 2 | `loo_err` | resampling | 0.832 | 2.30 | 98 | 2 |  |  |
| 3 | `cv_err` | resampling | 0.808 | 0.48 | 395 | 9 | 0.910 | 0.79 |
| 4 | `sub_out_err` | training data only, retrains | 0.807 | 0.50 | 383 | 9 | 0.894 | 0.75 |
| 5 | `cv2` | resampling | 0.758 | 0.79 | 395 | 9 | 0.862 | 0.89 |
| 6 | `sv_frac` | training data only | 0.735 | 2.09 | 49 | 1 |  |  |
| 7 | `holdout20` | resampling | 0.716 | 0.93 | 395 | 9 | 0.851 | 1.91 |
| 8 | `neg_logml` | training data only | 0.716 | 0.66 | 49 | 1 |  |  |
| 9 | `preq_err` | resampling | 0.714 | 0.77 | 395 | 9 | 0.827 | 1.05 |
| 10 | `gcv` | resampling | 0.708 | 2.33 | 49 | 1 |  |  |
| 11 | `lc_extrap` | resampling | 0.677 | 1.07 | 395 | 9 | 0.803 | 2.00 |
| 12 | `holdout10` | resampling | 0.668 | 0.93 | 395 | 9 | 0.809 | 1.95 |
| 13 | `loo_sq` | resampling | 0.662 | 2.29 | 49 | 1 |  |  |
| 14 | `cv_brier` | resampling | 0.640 | 1.00 | 288 | 6 | 0.804 | 1.27 |
| 15 | `cv_sub30` | resampling | 0.597 | 1.16 | 395 | 9 | 0.720 | 2.44 |
| 16 | `cp` | resampling | 0.524 | 10.65 | 49 | 1 |  |  |
| 17 | `sotl_mean` | training data only | 0.510 | 1.56 | 101 | 3 |  |  |
| 18 | `train_nll` | training data only | 0.482 | 1.99 | 297 | 7 | 0.603 | 11.17 |
| 19 | `train_err` | training data only | 0.482 | 4.84 | 395 | 9 | 0.535 | 8.78 |
| 20 | `neg_margin_mean` | training data only | 0.472 | 4.94 | 395 | 9 | 0.452 | 18.84 |
| 21 | `cv_nll` | resampling | 0.374 | 1.77 | 288 | 6 | 0.618 | 1.45 |
| 22 | `neg_margin10` | training data only | 0.310 | 6.04 | 395 | 9 | 0.394 | 23.97 |
| 23 | `log_path_over_margin` | training data only | 0.289 | 2.10 | 52 | 2 |  |  |
| 24 | `aicc` | training data only | 0.283 | 2.54 | 285 | 7 | -0.072 | 4.10 |
| 25 | `log_fro_over_margin` | training data only | 0.275 | 2.23 | 52 | 2 |  |  |
| 26 | `preq_codelen` | training data only, retrains | 0.274 | 1.87 | 292 | 7 | 0.509 | 1.93 |
| 27 | `log_spec_complexity_over_margin` | training data only | 0.271 | 2.09 | 52 | 2 |  |  |
| 28 | `tic` | training data only | 0.268 | 2.08 | 101 | 3 |  |  |
| 29 | `neg_laplace_logml` | training data only | 0.264 | 1.60 | 101 | 3 |  |  |
| 30 | `aic` | training data only | 0.258 | 2.38 | 297 | 7 | -0.054 | 4.33 |
| 31 | `log_prod_spec_over_margin` | training data only | 0.242 | 2.24 | 52 | 2 |  |  |
| 32 | `fisher_rao` | training data only | 0.236 | 2.67 | 52 | 2 |  |  |
| 33 | `recon_auc` | training data only, retrains | 0.209 | 9.77 | 383 | 9 | 0.271 | 27.88 |
| 34 | `rep_dbi` | training data only | 0.188 | 2.24 | 52 | 2 |  |  |
| 35 | `aic_gdf` | training data only, retrains | 0.164 | 2.72 | 297 | 7 | 0.157 | 3.90 |
| 36 | `remchg_neg_f` | training data only, retrains | 0.139 | 6.73 | 373 | 9 | 0.173 | 10.73 |
| 37 | `remchg_auc` | training data only, retrains | 0.110 | 7.33 | 380 | 9 | 0.122 | 13.57 |
| 38 | `hess_top_eig` | training data only | 0.095 | 2.66 | 101 | 3 |  |  |
| 39 | `eff_dim_z1` | training data only | 0.089 | 2.71 | 49 | 1 |  |  |
| 40 | `grad_var` | training data only | 0.087 | 3.10 | 52 | 2 |  |  |
| 41 | `flipchg_auc` | training data only, retrains | 0.081 | 7.53 | 383 | 9 | 0.187 | 14.31 |
| 42 | `bic` | training data only | 0.074 | 3.27 | 297 | 7 | -0.186 | 3.24 |
| 43 | `hess_trace` | training data only | 0.069 | 3.44 | 101 | 3 |  |  |
| 44 | `stable_rank_sum` | training data only | 0.042 | 3.38 | 52 | 2 |  |  |
| 45 | `sotl` | training data only | 0.038 | 1.62 | 101 | 3 |  |  |
| 46 | `flipchg_neg_f` | training data only, retrains | 0.023 | 6.68 | 381 | 9 | 0.173 | 10.12 |
| 47 | `eff_dim_diagF` | training data only | -0.007 | 3.34 | 52 | 2 |  |  |
| 48 | `n_free_sv` | training data only | -0.008 | 33.43 | 49 | 1 |  |  |
| 49 | `pacbayes_mag_flat` | training data only | -0.010 | 8.55 | 52 | 2 |  |  |
| 50 | `log_pacbayes_mag_flat` | training data only | -0.010 | 8.55 | 52 | 2 |  |  |
| 51 | `value_gini` | training data only, retrains | -0.015 | 5.38 | 367 | 9 | 0.009 | 10.91 |
| 52 | `steps_to_ce01` | training data only | -0.020 | 2.15 | 101 | 3 |  |  |
| 53 | `ww_alpha` | training data only | -0.023 | 2.05 | 52 | 2 |  |  |
| 54 | `recon_f95` | training data only, retrains | -0.023 | 11.75 | 305 | 9 | 0.022 | 28.83 |
| 55 | `pacbayes_flat` | training data only | -0.062 | 8.36 | 52 | 2 |  |  |
| 56 | `log_pacbayes_flat` | training data only | -0.062 | 8.36 | 52 | 2 |  |  |
| 57 | `eff_dim_hutch` | training data only | -0.074 | 4.73 | 52 | 2 |  |  |
| 58 | `log_sharpness` | training data only | -0.091 | 6.37 | 52 | 2 |  |  |
| 59 | `flip_rate_s03` | training data only | -0.093 | 11.44 | 393 | 9 | -0.044 | 25.63 |
| 60 | `flip_rate_s01` | training data only | -0.098 | 9.56 | 385 | 9 | -0.043 | 19.46 |
| 61 | `bic_gdf` | training data only, retrains | -0.101 | 4.13 | 297 | 7 | -0.161 | 5.74 |
| 62 | `value_negfrac` | training data only, retrains | -0.126 | 11.01 | 383 | 9 | -0.168 | 32.53 |
| 63 | `jacobian_norm` | training data only | -0.136 | 5.00 | 52 | 2 |  |  |
| 64 | `llc` | training data only | -0.195 | 9.61 | 52 | 2 |  |  |
| 65 | `log_prod_fro` | training data only | -0.206 | 7.48 | 52 | 2 |  |  |
| 66 | `proto_frac` | training data only | -0.219 | 13.61 | 383 | 9 | -0.198 | 36.62 |
| 67 | `mem_frac50` | training data only, retrains | -0.226 | 13.87 | 383 | 9 | -0.130 | 34.17 |
| 68 | `recon_f99` | training data only, retrains | -0.228 | 15.65 | 204 | 9 | -0.220 | 32.78 |
| 69 | `dof` | training data only | -0.248 | 9.93 | 395 | 9 | -0.284 | 17.94 |
| 70 | `dof_ratio` | training data only | -0.248 | 9.93 | 395 | 9 | -0.284 | 17.94 |
| 71 | `mem_mean` | training data only, retrains | -0.282 | 14.29 | 383 | 9 | -0.215 | 28.76 |
| 72 | `log_spec_complexity` | training data only | -0.310 | 8.25 | 52 | 2 |  |  |
| 73 | `input_sens` | training data only | -0.314 | 13.60 | 389 | 9 | -0.133 | 14.44 |
| 74 | `log_path_norm` | training data only | -0.320 | 10.75 | 52 | 2 |  |  |
| 75 | `glmc_dperp_ref` | training data only | -0.326 | 12.07 | 48 | 2 |  |  |
| 76 | `glmc_dperp_self` | training data only | -0.327 | 12.07 | 48 | 2 |  |  |
| 77 | `gdf` | training data only, retrains | -0.338 | 11.48 | 395 | 9 | -0.317 | 19.37 |
| 78 | `self_influence` | training data only, retrains | -0.341 | 11.50 | 394 | 9 | -0.318 | 19.37 |
| 79 | `sum_fro` | training data only | -0.374 | 16.66 | 150 | 4 |  |  |
| 80 | `rand_label_fit` | training data only, retrains | -0.392 | 13.73 | 393 | 9 | -0.371 | 27.49 |
| 81 | `radius_margin` | training data only | -0.408 | 21.59 | 98 | 2 |  |  |
| 82 | `ww_alpha_hat` | training data only | -0.419 | 14.01 | 52 | 2 |  |  |
| 83 | `neg_gsnr` | training data only | -0.420 | 9.65 | 52 | 2 |  |  |
| 84 | `log_prod_spec` | training data only | -0.423 | 13.04 | 52 | 2 |  |  |
| 85 | `dist_init` | training data only | -0.469 | 13.73 | 52 | 2 |  |  |
| 86 | `param_count` | training data only | -0.510 | 9.45 | 217 | 6 | -0.291 | 27.47 |
| 87 | `depth` | training data only | -0.625 | 17.67 | 49 | 1 |  |  |
| 88 | `n_leaves` | training data only | -0.652 | 11.67 | 147 | 3 |  |  |
| 89 | `cv_auc` | resampling | -0.661 | 15.28 | 384 | 8 | -0.774 | 34.67 |
| 90 | `mean_leaves` | training data only | -0.811 | 12.09 | 49 | 1 |  |  |
