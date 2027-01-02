# ICCAD-1 CNN

## Colab (T4 GPU)
1. Upload [iccad1_cnn_colab.ipynb](iccad1_cnn_colab.ipynb) *(v2, best)* or [iccad1_cnn_v1_colab.ipynb](iccad1_cnn_v1_colab.ipynb) *(v1)*.
2. Set **Runtime → T4 GPU**, click **Run all**, and upload [iccad1.zip](iccad1.zip).
3. Unzip the downloaded file into `cnn_outputs_v2/` *(v2)* or `cnn_outputs/` *(v1)*.

## PC (CPU)
```powershell
python dataset\img_to_csv.py   # only if index CSVs are missing
python cnn_v2.py               # v2 -> cnn_outputs_v2/
python cnn_v1.py               # v1 -> cnn_outputs/
```

## Compare & Results
```powershell
python compare_cnn_vs_ml.py
```
Results summary: [summury.md](summury.md)
