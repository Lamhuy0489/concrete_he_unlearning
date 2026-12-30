# Homomorphic Encryption and Unlearning for Concrete Strength Prediction

Code, filtered data and results for collaborative prediction of concrete compressive strength with homomorphic encryption (CKKS) and removal of a contributor by subtraction. Two data files are licensed for non-commercial use only; see `DATA_LICENSES.md`.

## Method in brief

1. Each laboratory computes two statistics, **A**ₖ and **b**ₖ, from its own mixes and test results and encrypts them with CKKS.
2. The server adds the ciphertexts. To remove a laboratory, it subtracts that laboratory's ciphertext.
3. For each release, the server masks the system with a random matrix **R** and adds Gaussian noise. The key holder decrypts and solves for the model.
4. A new laboratory adapts the shared model with two or three trial mixes of its own.

## Main results (RMSE in MPa, sources not used in training, five repetitions)

| Method | BCC | Plants | UNSW |
|---|---|---|---|
| Local formula, no sharing | 11.86 | 5.47 | 8.89 |
| XGBoost, raw data | 8.52 | 7.02 | 6.90 |
| Gaussian process, raw data | **7.63** | **5.35** | **6.38** |
| Proposed, encrypted | 7.71 | 5.67 | 6.86 |

Limits to keep in mind:

- A Gaussian process on pooled raw data reaches similar or slightly better accuracy. The advantages here are encryption, a single upload and removal by subtraction.
- On Plants it is not better than the local formula.
- The noise reduces leakage in the simulated attacks but gives no useful differential privacy guarantee.

## Layout

| Path | Content |
|---|---|
| `experiments/` | Scripts, filtered data (`bcc.csv`, `plants.csv`, `unsw.csv`) and raw outputs (`out_*/`) |
| `results/` | Text summaries of all experiments, with run logs in `results/logs/` |

## Reproducing the results

```bash
pip install -r requirements.txt
cd experiments
```

Run the scripts from `experiments/`. `DS` selects the data set (`bcc`, `plants` or `unsw`); the numbers are repetitions (seeds).

Rebuild the summaries from the stored outputs (a few minutes):

| Command | Reproduces |
|---|---|
| `python tong_bs.py` | `results/ket_qua_bo_sung.txt`: ablation, extra baselines, number of sources, noise level, intervals |
| `python tong_pb.py` | `results/ket_qua_phan_bien.txt`: components, removal against retraining |
| `python chi_tiet.py` | `results/ket_qua_chi_tiet.txt`: 28-day errors by strength and mix type |
| `python ung_dung.py` | `results/ket_qua_ung_dung.txt`: screening of trial mixes |
| `DS=bcc python gls_he.py sum` | `results/ket_qua_gls_bcc.txt` (also for `plants` and `unsw`) |
| `python hinh2.py` | `hinh2a.csv` and `hinh2b.json`: predicted against measured strength, and RMSE by number of trial mixes |

Rerun the experiments (CKKS runs and baselines take hours on a CPU):

| Command | Experiment |
|---|---|
| `DS=bcc python gls_he.py he 0 1 2 3 4` | Proposed method with CKKS |
| `DS=bcc python gls_he.py ro 0 1 2 3 4 5 6 7 8 9` | Plaintext runs, including the falsification tests |
| `DS=bcc python gls_he.py attack 0.5 1 2 4` | Leakage attack at several noise levels |
| `RS=0 DS=bcc python gls_he.py attack 0 2` | Leakage attack with masking alone (0) and with the proposed noise (2); `RS` sets the random seed, log in `results/logs/log_attack_c0_c2_3seed.txt` |
| `DS=bcc python ro_ri_khong_bao_ve.py` | Leakage without masking or noise, `results/ket_qua_ro_ri_khong_bao_ve.txt` |
| `DS=bcc python chon_he.py 0 0 1 2 3 4` | Hyperparameter selection under CKKS (seed, then folds) |
| `DS=bcc python phan_bien.py 0 1 2 3 4` | Components, removal, cost |
| `DS=bcc python phan_bien2.py lap 1 4 15 60` | Leakage under repeated releases |
| `DS=bcc python bo_sung.py ablation 0 1 2 3 4` | Ablation; other modes: `sophong`, `noise`, `baseline`, `quymo` |
| `DS=bcc python better.py ref 0 1 2 3 4` | Baselines on raw data: XGBoost and Gaussian process |
| `DS=bcc python kiem_toan.py goc 0 1 2 3 4` | Predictions used by `chi_tiet.py` and `ung_dung.py` |
| `python dp_uoc.py` | Lower estimate of the differential privacy parameter ε |

To rebuild the three CSV files, download ConcreteBench 1.0.2 (see `DATA_LICENSES.md`) and run `python prep.py <ConcreteBench>/data`.

### What to expect

Tested with Python 3.13 on Linux. Plaintext results are seeded and repeat exactly. CKKS runs use fresh keys, so they differ in the last digits (RMSE to within 0.0001 MPa). Run times depend on the machine.

Scripts share code by executing one another (`gls_he.py` loads `better.py`, which loads `final.py`), so keep them in one folder. Comments and result files are in Vietnamese without diacritics.

## Tóm tắt tiếng Việt

Repo chứa code, dữ liệu đã lọc và kết quả thí nghiệm. Các phòng thí nghiệm mã hóa thống kê tóm tắt bằng CKKS; server cộng để huấn luyện và trừ để gỡ một phòng; phòng mới hiệu chỉnh bằng hai hoặc ba mẻ trộn thử. Bắt đầu từ thư mục `results/` để xem số liệu, và `experiments/` để chạy lại.
