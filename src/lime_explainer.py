from lime.lime_tabular import LimeTabularExplainer

def explain_lime(model, X_train, X_test):
    explainer = LimeTabularExplainer(
        X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=["No Disease", "Disease"]
    )

    exp = explainer.explain_instance(
        X_test.values[0],
        model.predict_proba
    )

    return exp.as_list()