print("lime imported OK")
import sys
import pandas, numpy, sklearn, matplotlib, seaborn
import shap, lime, streamlit, joblib, pytest

print("Python:", sys.version.split()[0])
for m in (pandas, numpy, sklearn, matplotlib, seaborn,
          shap, streamlit, joblib, pytest):
    print(m.__name__, m.__version__)