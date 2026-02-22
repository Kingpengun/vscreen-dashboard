from flask import Flask, request, render_template
import pandas as pd
import io
import urllib.parse
from ai.featurize import compute_features
import joblib
import plotly.express as px
import plotly.io as pio
from rdkit.Chem import Draw, AllChem
from rdkit import Chem
import base64

app = Flask(__name__)
model_path="model_xgb.joblib"
clf = joblib.load(model_path)

def predict(smiles_list):
    feats = compute_features(smiles_list).fillna(0)
    # Ensure all columns expected by the model are present
    # This can be improved by saving column names during training
    # For now, we assume the featurizer is consistent.
    probs = clf.predict_proba(feats)[:,1]
    labels = clf.predict(feats)
    return feats, probs, labels

@app.route("/")
def dashboard():
    # The dashboard HTML is fine and does not need changes.
    return '''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>DockRx Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-main: #F4F7FC;
                --bg-card: #FFFFFF;
                --purple-accent: #653496;
                --green-accent: #56941E;
                --green-hover: #74B652;
                --text-dark: #1A202C;
                --text-muted: #718096;
                --border-color: #E2E8F0;
            }
            body { 
                font-family: 'Inter', sans-serif; 
                margin: 0;
                background-color: var(--bg-main);
                color: var(--text-dark);
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
            }
            .container {
                background-color: var(--bg-card);
                padding: 3em;
                border-radius: 16px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
                text-align: center;
                width: 90%;
                max-width: 600px;
                border: 1px solid var(--border-color);
            }
            h1 {
                color: var(--text-dark);
                margin-bottom: 0.5em;
                font-weight: 700;
            }
            p {
                color: var(--text-muted);
                font-weight: 400;
                margin-bottom: 2.5em;
                font-size: 1.1em;
                max-width: 400px;
                margin-left: auto;
                margin-right: auto;
            }
            input[type="file"]::file-selector-button {
                background-color: var(--bg-card);
                color: var(--purple-accent);
                border: 1px solid var(--purple-accent);
                padding: 12px 20px;
                border-radius: 8px;
                cursor: pointer;
                transition: all 0.3s ease;
            }
            input[type="file"]::file-selector-button:hover {
                background-color: var(--purple-accent);
                color: white;
            }
            input[type="submit"] {
                background-color: var(--green-accent);
                color: white;
                font-weight: 500;
                font-size: 1em;
                padding: 14px 35px;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                transition: all 0.3s ease;
                margin-top: 1.5em;
            }
            input[type="submit"]:hover {
                background-color: var(--green-hover);
                transform: translateY(-2px);
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>DockRx Screening</h1>
            <p>Upload your molecular data to begin analysis.</p>
            <form action="/result" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept=".csv" required>
                <br>
                <input type="submit" value="Initiate Screening">
            </form>
        </div>
    </body>
    </html>
    '''

@app.route("/result", methods=["POST"])
def result():
    file = request.files.get("file")
    if not file or not file.filename:
        return "Error: No file submitted", 400
        
    df = pd.read_csv(file)
    if 'smiles' not in df.columns:
        return "Error: CSV must contain a 'smiles' column", 400

    smiles_list = df['smiles'].dropna().tolist()
    features_df, probabilities, labels = predict(smiles_list)
    df['probability_active'] = probabilities
    label_map = {1: "Active", 0: "Inactive"}
    df['prediction'] = [label_map.get(label) for label in labels]

    final_df = pd.merge(df, features_df, left_on='smiles', right_index=True, how='left')

    active_count = (final_df['prediction'] == 'Active').sum()
    total_count = len(final_df)
    percent_active = round((active_count / total_count) * 100, 2) if total_count > 0 else 0

    # --- Find Top Hit and Generate Image ---
    img_str = None
    top_hit_data = {}
    if not final_df.empty:
        # Use idxmax() for a more direct way to get the top row
        high_row = final_df.loc[final_df['probability_active'].idxmax()]
        smiles = high_row['smiles']
        
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            img = Draw.MolToImage(mol, size=(400, 400))
            buffer = io.BytesIO()
            img.save(buffer, format='png')
            img_str = base64.b64encode(buffer.getvalue()).decode()
        
        top_hit_data = {
            'highProb': high_row['probability_active'],
            'smiles': smiles,
            'molWt': round(high_row.get('MolWt', 0), 2),
            'logP': round(high_row.get('LogP', 0), 3),
            'TPSA': round(high_row.get('TPSA', 0), 2),
            'HDonors': high_row.get('HDonors', 0),
            'HAcceptors': high_row.get('HAcceptors', 0),
            'QED': round(high_row.get('QED', 0), 3),
            'NumRotatableBonds': high_row.get('NumRotatableBonds', 0),
            'FractionCSP3': round(high_row.get('FractionCSP3', 0), 3),
            'NumAromaticRings': high_row.get('NumAromaticRings', 0),
            'LabuteASA': round(high_row.get('LabuteASA', 0), 2),
            'img_str': img_str
        }

    # --- Chart Generation ---
    final_df['MACCS_105_Present'] = final_df['MACCS_105'].apply(lambda x: 'Present' if x == 1 else 'Absent')
    fig = px.violin(
        final_df, x="prediction", y="LabuteASA", color="MACCS_105_Present",
        box=True, title="Feature Analysis: LabuteASA by Activity & MACCS_105 Presence",
        labels={"LabuteASA": "Approx. Surface Area", "prediction": "Predicted Activity"},
        color_discrete_map={"Present": "#74B652", "Absent": "#653496"}
    )
    fig.update_layout(
        paper_bgcolor='#FFFFFF', 
        plot_bgcolor='#FFFFFF', 
        font_color='#1A202C',
        legend_title_text='MACCS_105'
    )
    chart_html = pio.to_html(fig, full_html=False, include_plotlyjs='cdn')

    # --- Prepare Data for Download ---
    csv_data = final_df.to_csv(index=False)
    encoded_csv = urllib.parse.quote(csv_data)

    return render_template('result.html', 
                           total=total_count, 
                           active=active_count,
                           percent_active=percent_active,
                           encoded_csv_data=encoded_csv,
                           chart_html=chart_html,
                           **top_hit_data) # Unpack the dictionary of top hit data

if __name__ == "__main__":
    app.run(debug=True)