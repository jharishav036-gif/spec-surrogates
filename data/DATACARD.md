# Data card

All datasets are generated deterministically by
`python -m src.data` from the seeds recorded in `src/data.py`.
The splits follow the anti-leakage protocol: the training pool,
the calibration trajectories, and the test trajectories are
generated from independent seeds; the validation split is the
contiguous tail of the pool (time-ordered); normalisation
statistics are computed on the training region only.

| system | frames pool | train pairs | calib / test |
|---|---|---|---|
| lorenz | 10 000 (t = 1000) | up to 8 000 | 24 / 20 x 1001 frames |
| robertson | 40 traj x 161 log-frames | 6 240 | 16 / 10 x 161 |
| ks | 5 000 (t = 1250) | up to 4 096 | 12 / 10 x 241 frames |
| pendulum | 30 traj x 2 000 | up to 8 192 | 16 / 20 x 601 frames |

## SHA-256 checksums

### lorenz
- pool: 912739b27c93d5c352d4ae7cb114fc2a42df62e7b82174f33bc376e6a6c20f51
- calib: 6b0af19fab275a8e7c58b30cd5a6534d06809b34a73a1b3808e7c3eb337e7788
- test: c1843622eb909c602ae754b77ea0d1fbab6debc4765d346ded28941965f2c761
- test_rho13.0: 93c53e4f1472d1872825ab78e29f9b937fed1c893e11a22c078a0b6855bcd698
- test_rho24.5: fc1a2a14ccfb4ab4f4b41be5ee49395f10c756064e1846a9003c912f820706fd
- test_rho35.0: 300c8fc92b9d8905dcf5a46ce2809ff5cd8860ad7bad6ce965c3248e520c7a03
- test_rho40.0: 4be104143dd921d3068fa3c3fd2a788cd30aa7e88e8b1521491072017b0a1cd4
- test_rho50.0: ee03e2a630b4f4f31a50f03acbcfd669e7db2b73ee08b7c6aa686443620be208
- finetune_rho35: adb6f04e2dff8e525736a2fe6018b0f44b7dfa1bcdc5d6c462e53ff143265645

### robertson
- pool: 22d81fe8afc2ed624be6cfa85cc14ce53e5f306d06e973db4345a2a598cfd36b
- val: fb6043b4875c00211e44985185a6487a16ba759ea028d0f465b994c70d589ba2
- calib: a4cf567b06cc638470012951db70797aa6856015019ef2494a2ed2909a4daa9e
- test: f480329369e969d061e6f7eecea4542a9df10b6220080a38e2da1781d8e1f1ad
- test_k1_0.02: e879d63ac8653ba1095c3751c3908b661853086548fdd94152c4cfe4436cb200
- test_k1_0.08: cbec364093aa7da71f8dae49813b05ef6c54b96f4ad872d00aab87005a07f48e

### ks
- pool: d075792992b50d6b616459e8b91d574adde43f2c38b4aa21fb9b023eca4b8b10
- calib: 6b815ab745ac8862bcb1f9a815a03f104f2d66c92caa85e62c75ddc5c58b9d4c
- test: 6d620fc405acb64668415f9f42c4819a44b4b9d66ba808204022e71739c79c03
- test_L16.0: b683cc9f134bef17bc5c8485bae8f53e7ede375002953b6b4c9c932e6e65c81a
- test_L32.0: 702b50482b844a67fd031a870693e892e2e6b52ae91461314f124515747ffaa7

### pendulum
- pool: 81570e1cf803f8619124deac82e5e311275e2145dced36c2f052e1b26ad9b6c6
- val: 95f0a211a0dfb68905430999a01e871ce2fe03e3e4eadd877b733b0609eaa819
- calib: 4c67805e22b17e5752cb760978edc0295a69c5c87b9b6c7cacd7f14cb5b164da
- test: 80e47ff4f989a88747d2e9e238a3558b8ae998e33b3c47fcd6e3c519d08b4cc7

