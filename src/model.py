from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import loguniform, randint, uniform
import xgboost as xgb

def get_model(model_name, params=None):

    models = {
        'XGBoost': xgb.XGBClassifier(
        objective='binary:logistic',
        scale_pos_weight= 77.88 / 22.12, 
        tree_method='hist',                 
        eval_metric='logloss',        
        enable_categorical=True,    
        n_jobs=1,                          
        random_state=42
        ),

        'HGBC': HistGradientBoostingClassifier(
            random_state=42,
            class_weight='balanced',
            early_stopping=True,
            categorical_features=['SEX', 'MARRIAGE', 'EDUCATION']
        )
    }

    if model_name not in models:
        raise ValueError(f"Model {model_name} is not available.")

    model = models[model_name]

    if params:
        model.set_params(**params)

    return model



def get_param_space(model_name='XGBoost'):

    params_space = {
        'XGBoost': {
            'learning_rate': loguniform(0.01, 0.2),
            'n_estimators': randint(100, 500),
            'max_depth': randint(3, 8),
            'min_child_weight': randint(1, 8),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4)
        }, 

        'HGBC': {
            'learning_rate': loguniform(0.01, 0.2),
            'max_iter': randint(100, 300),
            'max_depth': [None, 5, 10, 15, 20],
            'l2_regularization': loguniform(1e-4, 10.0),
            'min_samples_leaf': randint(10, 50)
        }
    }

    if model_name not in params_space.keys():
        raise ValueError(f"Search space for {model_name} is not defined.")

    return params_space[model_name]