from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

def train_models(X_train, X_test, y_train, y_test):
    models = {}

    rf = RandomForestClassifier(n_estimators=200, max_depth=5)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1)
    xgb.fit(X_train, y_train)
    xgb_acc = accuracy_score(y_test, xgb.predict(X_test))

    models["rf"] = (rf, rf_acc)
    models["xgb"] = (xgb, xgb_acc)

    return models