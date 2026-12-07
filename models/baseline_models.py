from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

def get_baseline_models(random_state=42):
    """
    Returns a dictionary of candidate baseline classification models.
    """
    models = {
        'Dummy_Classifier': DummyClassifier(strategy='most_frequent'),
        'Logistic_Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=random_state),
        'Decision_Tree': DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=random_state),
        'Random_Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=random_state),
        'Extra_Trees': ExtraTreesClassifier(n_estimators=100, class_weight='balanced', random_state=random_state),
        'Support_Vector_Machine': SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=random_state),
        'K_Nearest_Neighbors': KNeighborsClassifier(n_neighbors=5, weights='distance'),
        'Gradient_Boosting': GradientBoostingClassifier(n_estimators=100, random_state=random_state)
    }
    return models
