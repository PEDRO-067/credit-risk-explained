import sqlite3
import numpy as np
import shap
import joblib
if __package__:
    from . import config
else:
    import config


def setup_database(db_name=config.DATABASE_PATH):

    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS risk_predictions (
            client_id INTEGER PRIMARY KEY,
            prediction REAL,
            risk_probability REAL,
            main_reason_1 TEXT,
            main_value_1 REAL,
            main_reason_2 TEXT,
            main_value_2 REAL,
            main_reason_3 TEXT,
            main_value_3 REAL,
            counter_reason_1 TEXT,
            counter_value_1 REAL,
            processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    return conn


def extract_top_shap_features(
    shap_values,
    feature_names,
    row_idx,
    prediction,
    counter_threshold=0.30
):
    """
    Extracts the main SHAP contributors supporting the prediction
    and the most relevant opposing factor, if applicable.
    """

    client_shap = shap_values[row_idx]

    if prediction == 1:
        # Select features increasing the predicted risk
        same_direction = np.where(client_shap > 0)[0]
        opposite_direction = np.where(client_shap < 0)[0]

        ordered_same = same_direction[
            np.argsort(client_shap[same_direction])[::-1]
        ]

        ordered_opposite = opposite_direction[
            np.argsort(np.abs(client_shap[opposite_direction]))[::-1]
        ]

    else:
        # Select features decreasing the predicted risk
        same_direction = np.where(client_shap < 0)[0]
        opposite_direction = np.where(client_shap > 0)[0]

        ordered_same = same_direction[
            np.argsort(np.abs(client_shap[same_direction]))[::-1]
        ]

        ordered_opposite = opposite_direction[
            np.argsort(client_shap[opposite_direction])[::-1]
        ]

    # Extract top contributing features
    main_reasons = []

    for idx in ordered_same[:3]:
        main_reasons.append({
            "feature": feature_names[idx],
            "shap_value": float(client_shap[idx])
        })

    while len(main_reasons) < 3:
        main_reasons.append({"feature": None, "shap_value": None})

    # Extract opposing factor if relevant
    counter_reason = {"feature": None, "shap_value": None}

    if len(ordered_opposite) > 0:
        biggest_main = abs(client_shap[ordered_same[0]]) if len(ordered_same) else 0.0
        best_opposite_idx = ordered_opposite[0]
        opposite_value = abs(client_shap[best_opposite_idx])

        if opposite_value >= counter_threshold * biggest_main:

            counter_reason = {
                "feature": feature_names[best_opposite_idx],
                "shap_value": float(client_shap[best_opposite_idx])
            }

    return main_reasons, counter_reason



def run_batch_processing(df_clients, model, db_conn):
    """
    Generates predictions, computes SHAP explanations,
    and stores results.
    """

    print(f"Processing batch of {len(df_clients)} clients...")

    if 'ID' not in df_clients.columns:
        raise ValueError(
            "df_clients precisa conter uma coluna 'ID' com o identificador "
            "real do cliente antes do processamento em batch."
        )
 
    client_ids = df_clients['ID'].values
    X = df_clients.drop(columns=['ID', 'DEFAULT'], errors='ignore')

    # Use the positive-class output as an uncalibrated risk score.
    risk_scores = model.predict_proba(X)[:, 1]
    predictions = model.predict(X)

    print("Computing SHAP values...")

    # Pass explainer as parameter to avoid reinitialization
    explainer = shap.TreeExplainer(model)

    # Compute SHAP values for each client
    shap_values = explainer(X).values

    # Verify the shap_values dimension
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
 
    assert shap_values.ndim == 2, (
        f"Formato inesperado de shap_values: {shap_values.shape}. "
        "Esperado (n_amostras, n_features)."
    )

    print("Saving predictions to database...")

    cursor = db_conn.cursor()

    for i in range(len(client_ids)):

        c_id = int(client_ids[i])
        risk_score = float(risk_scores[i])
        prediction = int(predictions[i])

        # Extract client-specific SHAP explanations
        main_reasons, counter_reason = extract_top_shap_features(
            shap_values,
            X.columns,
            i,
            prediction
        )

        cursor.execute('''
            INSERT OR REPLACE INTO risk_predictions 
            (
                client_id,
                prediction,
                risk_probability,
                main_reason_1,
                main_value_1,
                main_reason_2,
                main_value_2,
                main_reason_3,
                main_value_3,
                counter_reason_1,
                counter_value_1
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''',
        (
            c_id,
            prediction,
            risk_score,

            main_reasons[0]['feature'],
            main_reasons[0]['shap_value'],

            main_reasons[1]['feature'],
            main_reasons[1]['shap_value'],

            main_reasons[2]['feature'],
            main_reasons[2]['shap_value'],

            counter_reason['feature'],
            counter_reason['shap_value'],
        ))

    db_conn.commit()

    print("Batch processing completed successfully!")


if __name__ == "__main__":

    # Load trained model
    model = joblib.load(config.PROCESSED_DATA_DIR / "trained_xgb.pkl")

    # Load client batch (X_test for simulation)
    df_batch = joblib.load(config.PROCESSED_DATA_DIR / "X_test_forGemini.pkl")

    # Setup database and process batch
    conn = setup_database()
    try:
        run_batch_processing(df_batch, model, conn)
    finally:
        conn.close()
