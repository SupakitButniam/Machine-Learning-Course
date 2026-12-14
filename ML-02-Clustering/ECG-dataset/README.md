# ECG-dataset

The dataset is **not stored in this repository** (it is large). Download it from Kaggle:

https://www.kaggle.com/datasets/shayanfazeli/heartbeat

and place `mitbih_train.csv` in this folder (the other files are not needed):

```
ECG-dataset/
└── mitbih_train.csv     # 87,554 rows x 188 columns, no header (187 signal values + label)
```

Label column (index 187): 0 = N (Normal), 1 = S (Supraventricular), 2 = V (Ventricular), 3 = F (Fusion), 4 = Q (Unknown).
The labels are used only to evaluate the clusters, never to train K-Means.
