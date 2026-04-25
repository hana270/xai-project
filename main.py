from src.database import init_db, save_result
from src.data_loader import load_data
from src.preprocessing import split_data
from src.model_trainer import train_models
from src.shap_explainer import explain_shap
from src.lime_explainer import explain_lime
from src.visualizer import plot_accuracy

def main():
    print("Initialisation DB...")
    init_db()

    print("Chargement données...")
    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Training models...")
    models = train_models(X_train, X_test, y_train, y_test)

    plot_accuracy(models)

    for name, (model, acc) in models.items():
        print(f"{name} Accuracy: {acc}")

        save_result(name, acc)

        print("SHAP...")
        explain_shap(model, X_test)

        print("LIME...")
        lime_exp = explain_lime(model, X_train, X_test)

        print("LIME Explanation:", lime_exp)

if __name__ == "__main__":
    main()