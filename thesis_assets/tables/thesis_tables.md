# Thesis Empirical Validation & Scouting Tables

## Table 1: 2026 ERL 5-Role Psychometric Validation Summary

| Role     |   n |   Comp r_sb |   P1 r_sb |   P2 r_sb |   P3 r_sb |   P4 r_sb |   Max Pillar r |   Draft Bias r |   Skew |
|:---------|----:|------------:|----------:|----------:|----------:|----------:|---------------:|---------------:|-------:|
| Top Lane | 179 |       0.813 |     0.822 |     0.592 |     0.729 |     0.77  |          0.68  |         -0.226 |  0.893 |
| Jungle   | 174 |       0.849 |     0.776 |     0.71  |     0.76  |     0.707 |          0.603 |         -0.031 |  0.752 |
| Mid Lane | 176 |       0.899 |     0.914 |     0.783 |     0.735 |     0.797 |          0.681 |         -0.113 |  0.69  |
| Bot Lane | 172 |       0.921 |     0.941 |     0.824 |     0.703 |     0.83  |          0.736 |         -0.04  |  0.747 |
| Support  | 166 |       0.928 |     0.817 |     0.954 |     0.781 |     0.78  |          0.636 |         -0.166 |  0.448 |

## Table 2: Pooled 2022-2026 Selection Validity (Strict LEC Call-Ups, n=67 / N=3,185)

| Model / Baseline               |   ROC-AUC | Top-15 Capture (%)   | Delta AUC vs Full   | Bootstrap p   |
|:-------------------------------|----------:|:---------------------|:--------------------|:--------------|
| Full Pipeline (LOTO + Tanh)    |     0.921 | 68.7%                | --                  | --            |
| Ablation: Context Skill Only   |     0.852 | 58.2%                | +0.069              | <0.001        |
| Ablation: League Strength Only |     0.901 | 65.7%                | +0.020              | 0.1944        |
| Naive 4-Stat Box Composite     |     0.846 | 49.3%                | +0.075              | <0.001        |
| Naive Raw Win Rate             |     0.87  | 40.3%                | +0.051              | 0.0028        |
| Naive Raw KDA                  |     0.8   | 35.8%                | +0.121              | <0.001        |
| Naive Raw GD@15                |     0.766 | 29.9%                | +0.155              | <0.001        |
| Naive Raw DPM / VSPM (Sup)     |     0.691 | 23.9%                | +0.230              | <0.001        |

## Table 3: Pooled 2022-2026 Cross-Tier Translation Validity (Pure Fresh Call-Ups, n=56)

| 2022-25 ERL Metric        |   Pearson r | p (r)   |   Spearman rho | p (rho)   |   Mean Delta Z |
|:--------------------------|------------:|:--------|---------------:|:----------|---------------:|
| Composite (4P Holistic)   |       0.269 | 0.0453  |          0.222 | 0.1004    |         -0.888 |
| Indiv 3-Pillar (P1+P2+P4) |       0.305 | 0.0223  |          0.28  | 0.0364    |         -0.846 |
| Indiv 3P -> Full LEC OVR  |       0.26  | 0.0534  |          0.252 | 0.0606    |         -0.848 |
| Context Skill Only -> OVR |       0.343 | 0.0097  |          0.246 | 0.0671    |         -0.563 |
| P1 (Early / RAPM)         |       0.394 | 0.0027  |          0.302 | 0.0237    |         -1.126 |
| P2 (Combat / Vision)      |       0.328 | 0.0137  |          0.357 | 0.0069    |         -0.901 |
| P3 (Macro / Obj / Ply)    |       0.328 | 0.0134  |          0.315 | 0.0181    |         -1.015 |
| P4 (Survivability)        |       0.577 | <0.001  |          0.489 | <0.001    |         -0.512 |

## Table 4: 2026 ERL Top-5 Prospects per Role (Prospect-Calibrated FIFA Scale)

| Role   |   Rank | Player      | Team                        | League   |   G |   OVR |   P1 |   P2 |   P3 |   P4 |   DPT |   DRF | Draft Context       |
|:-------|-------:|:------------|:----------------------------|:---------|----:|------:|-----:|-----:|-----:|-----:|------:|------:|:--------------------|
| TOP    |      1 | Kryze       | Solary                      | LFL      | 108 |    79 |   86 |   75 |   82 |   81 |    63 |    59 | Balanced Draft      |
| TOP    |      2 | Carlsen     | Galions                     | LFL      | 122 |    78 |   82 |   79 |   78 |   80 |    64 |    55 | Counter-Pick Luxury |
| TOP    |      3 | Adam        | ZYB Esport                  | LFL      |  54 |    76 |   79 |   74 |   79 |   75 |    78 |    57 | Counter-Pick Luxury |
| TOP    |      4 | Irrelevant  | Berlin International Gaming | PRM      | 115 |    75 |   81 |   86 |   75 |   67 |    61 |    64 | Balanced Draft      |
| TOP    |      5 | Kozi        | UCAM Esports                | LES      | 103 |    74 |   77 |   73 |   77 |   72 |    61 |    54 | Counter-Pick Luxury |
| JNG    |      1 | Zicssi      | Solary                      | LFL      | 108 |    78 |   81 |   77 |   85 |   79 |    68 |    69 | Weak-Side Burden    |
| JNG    |      2 | Thayger     | Galions                     | LFL      | 122 |    78 |   82 |   74 |   79 |   81 |    69 |    55 | Counter-Pick Luxury |
| JNG    |      3 | Markoon     | G2 NORD                     | PRM      | 120 |    76 |   76 |   77 |   72 |   85 |    77 |    62 | Balanced Draft      |
| JNG    |      4 | Daglas      | Team Heretics Academy       | LES      |  27 |    74 |   79 |   65 |   77 |   79 |    67 |    56 | Counter-Pick Luxury |
| JNG    |      5 | Yukino      | Karmine Corp Blue           | LFL      |  82 |    74 |   85 |   67 |   81 |   72 |    57 |    64 | Balanced Draft      |
| MID    |      1 | Kamiloo     | Karmine Corp Blue           | LFL      |  82 |    76 |   82 |   81 |   75 |   77 |    70 |    54 | Counter-Pick Luxury |
| MID    |      2 | SAKEN       | ZYB Esport                  | LFL      |  52 |    76 |   77 |   75 |   79 |   79 |    65 |    67 | Weak-Side Burden    |
| MID    |      3 | PowerOfEvil | Eintracht Spandau           | PRM      |  95 |    74 |   72 |   70 |   78 |   86 |    62 |    65 | Balanced Draft      |
| MID    |      4 | OMON        | Galions                     | LFL      | 122 |    74 |   81 |   86 |   77 |   63 |    73 |    56 | Counter-Pick Luxury |
| MID    |      5 | ESCIK       | UCAM Esports                | LES      | 103 |    73 |   72 |   76 |   75 |   75 |    69 |    67 | Weak-Side Burden    |
| BOT    |      1 | HARPOON     | Galions                     | LFL      | 122 |    76 |   85 |   82 |   78 |   69 |    68 |    64 | Balanced Draft      |
| BOT    |      2 | Aetinoth    | Solary                      | LFL      | 107 |    75 |   82 |   79 |   82 |   65 |    72 |    64 | Balanced Draft      |
| BOT    |      3 | Looki       | Karmine Corp Blue           | LFL      |  52 |    75 |   76 |   81 |   76 |   81 |    70 |    72 | Weak-Side Burden    |
| BOT    |      4 | 3XA         | Joblife                     | LFL      |  46 |    73 |   77 |   69 |   78 |   76 |    54 |    63 | Balanced Draft      |
| BOT    |      5 | Hype        | Misa Esports                | TCL      |  37 |    73 |   81 |   68 |   75 |   75 |    69 |    58 | Balanced Draft      |
| SUP    |      1 | Piero       | Solary                      | LFL      | 107 |    76 |   80 |   85 |   82 |   72 |    75 |    67 | Weak-Side Burden    |
| SUP    |      2 | Zoelys      | Galions                     | LFL      | 122 |    74 |   85 |   73 |   78 |   73 |    72 |    52 | Counter-Pick Luxury |
| SUP    |      3 | Stend       | ZYB Esport                  | LFL      |  24 |    73 |   82 |   69 |   74 |   78 |    77 |    50 | Counter-Pick Luxury |
| SUP    |      4 | Rekkles     | Witchcraft                  | EM       |  10 |    73 |   78 |   75 |   70 |   85 |    71 |    64 | Balanced Draft      |
| SUP    |      5 | Batuuu      | Team Heretics Academy       | LES      |  92 |    73 |   72 |   76 |   77 |   76 |    78 |    40 | Counter-Pick Luxury |
