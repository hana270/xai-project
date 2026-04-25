import shap
import matplotlib.pyplot as plt

def explain_shap(model, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig("shap_summary.png")
    plt.close()

    return shap_values