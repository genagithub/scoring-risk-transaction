import pandas as pd
import numpy as np
import plotly.graph_objects as go
import dash
from dash import html, dcc, dash_table
from dash.dependencies import Output, Input, State
from sklearn.model_selection import train_test_split
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from category_encoders import TargetEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.calibration import CalibratedClassifierCV


df_original = pd.read_csv("data/commercial_planning.csv", encoding="latin-1")

final_states = ["CLOSED", "COMPLETE", "CANCELED", "SUSPECTED_FRAUD"]
df_original = df_original[df_original["Order Status"].isin(final_states)]
df_original["Order Success"] = df_original["Order Status"].isin(["COMPLETE", "CLOSED"]).astype(int)
df_original["Shipping Mode"] = df_original["Shipping Mode"].replace("Standard Cla", "Standard Class")
df_original["Discount Ratio"] = df_original["Order Discount"] / df_original["Product Price"]

df = df_original.copy()

df.drop(columns=["Order Status","Order Discount"], inplace=True)
df = df[df["Discount Ratio"] <= 0.8]
df = df.reset_index(drop=True)

def caps_outliers(df, columns):
    caps_high = {}
    for col in columns:
        P99 = df[col].quantile(0.99)
        df[col] = df[col].clip(upper=P99)
        caps_high[col] = P99
    return df, caps_high

df, caps = caps_outliers(df, ["Product Price", "Discount Ratio"])

numeric_vars = ["Days for shipment (scheduled)", "Product Price"]
numeric_var_limited = ["Discount Ratio"]
categorical_vars = ["Order Region", "Category Name", "Shipping Mode"]

X = df[categorical_vars + numeric_vars + numeric_var_limited]
y = df["Order Success"]

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42,
                                                    stratify=y)

umbral = 0.025
categories_distribution = X_train["Category Name"].value_counts(normalize=True)
valid_categories = categories_distribution[categories_distribution > umbral].index

def group_rare_categories(X, valid_cats=valid_categories):
    X = X.copy()
    X["Category Name"] = X["Category Name"].where(X["Category Name"].isin(valid_cats), "OTHERS")
    return X
    
rare_grouper = FunctionTransformer(group_rare_categories)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_vars),
        ("cat", TargetEncoder(), categorical_vars)
    ],
    remainder="passthrough" 
)

preprocess_pipeline = Pipeline([
    ("rare_groups", rare_grouper),
    ("encoding_and_scaling", preprocessor)
])

X_train_processed = preprocess_pipeline.fit_transform(X_train, y_train)
X_test_processed = preprocess_pipeline.fit_transform(X_test, y_test)

feature_names = numeric_vars + categorical_vars + numeric_var_limited

X_train_processed = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
X_test_processed = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

knn_classifier = KNeighborsClassifier(n_neighbors=5)

bagging_knn = BaggingClassifier(
    estimator=knn_classifier,
    n_estimators=100,       
    max_samples=0.3,
    bootstrap=True,
    n_jobs=1             
)
bagging_knn.fit(X_train_processed, y_train)
calibrated_model = CalibratedClassifierCV(estimator=bagging_knn, method="sigmoid")
calibrated_model.fit(X_test_processed, y_test)

probs_hist = calibrated_model.predict_proba(X_test_processed)[:, 0]  
prices_hist = X_test["Product Price"]  

loss_hist = probs_hist * prices_hist

q50 = round(loss_hist.median(), 2)
q75 = round(loss_hist.quantile(0.75), 2)

categories_input = group_rare_categories(df)

probability_text = html.B(id="probability", children=[], style={})
loss_text = html.B(id="loss", children=[], style={})
action_text = html.B(id="action", children=[], style={"fontWeight":"500"})

app = dash.Dash(__name__)
server = app.server

app.layout =  html.Div(id="body", className="e4_body", children=[
    html.Div(id="div_title", className="e4_div_title", children=[
        html.H1("Recomendaciones operativas en planificaciones comerciales", id="title", className="e4_title"), 
        html.Span("—", style={"color": "#95a5a6"}), 
        html.A("Documentación📖", href="https://github.com/genagithub/scoring-risk-transaction/blob/main/README.md", target="_blank", id="link", className="e4_link")]),
    html.Div(id="dashboard", className="e4_dashboard", children=[
        html.Div(id="graph_div", className="e4_graph_div", children=[
            dcc.Graph(id="barchar", className="e4_graph", figure={}),
            html.Div(id="table_div", className="e4_graph", children=[
                dash_table.DataTable(id="table",
                      columns=[
                          {"name": "Días de envío (programado)", "id": "Days for shipment (scheduled)"},
                          {"name": "Región", "id": "Order Region"},
                          {"name": "Categoría", "id": "Category Name"},
                          {"name": "Precio del producto", "id": "Product Price"},
                          {"name": "Tasa de descuento", "id": "Discount Ratio"},
                          {"name": "Tipo de envío", "id": "Shipping Mode"},
                          {"name": "Riesgo de fracaso", "id": "Fail Risk"} 
                      ],
                      data=[], 
                      fill_width=True,
                      style_table={"width":"100%", "minWidth":"100%", "maxHeight":"95%", "overflowY": "auto"},
                      style_cell={"textAlign":"left","padding":"5px","fontFamily":"Arial","fontSize":"12px","whiteSpace":"normal","height":"auto"}, 
                      style_header={"backgroundColor":"#f4f4f4","fontWeight":"bold"})])
        ]),
        html.Div(id="input_div", style={"display":"flex","flexWrap":"wrap","gap":"10px"}, children=[
            dcc.Input(id="input_1", type="number", placeholder="Días envío", style={"width":"75px"}),
            dcc.Input(id="input_2", type="number", placeholder="Precio Producto", style={"width":"75px"}),
            dcc.Input(id="input_3", type="number", placeholder="Ratio Descuento", style={"width":"75px"}),
            dcc.Dropdown(id="input_4", options=[{"label": i, "value": i} for i in df["Order Region"].unique()], placeholder="Región", className="e4_dropdown", style={"width":"150px"}),
            dcc.Dropdown(id="input_5", options=[{"label": i, "value": i} for i in categories_input["Category Name"].unique()], placeholder="Categoría", className="e4_dropdown", style={"width":"150px"}),
            dcc.Dropdown(id="input_6", options=[{"label": i, "value": i} for i in df["Shipping Mode"].unique()], placeholder="Tipo Envío", className="e4_dropdown", style={"width":"150px"}),
            html.Button(id="button", className="e4_button", children="Enviar", n_clicks=0)
        ]),
        html.Div(id="prescription_div", className="e4_prescription_div", children=[
            html.P(["Nivel de riesgo: ", probability_text], className="e4_predict"),
            html.P(["Pérdida estimada: ", loss_text], className="e4_predict"),
            html.P(action_text, className="e4_predict")
        ])
    ])
])


@app.callback(
    [Output(component_id="barchar",component_property="figure"),
    Output(component_id="probability",component_property="children"),
    Output(component_id="probability",component_property="style"),
    Output(component_id="loss",component_property="children"),
    Output(component_id="loss",component_property="style"),
    Output(component_id="action",component_property="children"),
    Output(component_id="table", component_property="data")],
    [Input(component_id="button",component_property="n_clicks")],
    [State(component_id="input_1",component_property="value"),
    State(component_id="input_2",component_property="value"),
    State(component_id="input_3",component_property="value"),
    State(component_id="input_4",component_property="value"),
    State(component_id="input_5",component_property="value"),
    State(component_id="input_6",component_property="value"),
    State(component_id="table", component_property="data")]
)

def get_risk_prob(n_clicks, var_1, var_2, var_3, var_4, var_5, var_6, table_data):
  
    fig_what_if = go.Figure()
    prob_fail_text = "0.0%"
    loss_text = "$0.00"
    action_text = ""
    style_res1 = {"color": "black"}
    style_res2 = {"color": "black"}
    if table_data is None:
        table_data = []
    
    inputs = [var_1, var_2, var_3, var_4, var_5, var_6]
    
    if n_clicks and n_clicks > 0 and all(v is not None for v in inputs):
        
        new_object = pd.DataFrame({
            "Days for shipment (scheduled)": [float(var_1)],
            "Product Price": [float(var_2)],
            "Discount Ratio": [float(var_3 / 100)],
            "Order Region": [str(var_4)],
            "Category Name": [str(var_5)],
            "Shipping Mode": [str(var_6)]
        })

        product_price = float(new_object["Product Price"][0])
        discount_ratio = float(new_object["Discount Ratio"][0])

        object_processed = preprocess_pipeline.transform(new_object)
        object_processed = pd.DataFrame(object_processed, columns=feature_names)
        
        prob_fail = bagging_knn.predict_proba(object_processed)[0,0] * 100
        loss_income = (prob_fail / 100) * product_price
        
        if loss_income <= q50:
            loss_text = f"${loss_income:,.2f} (Exposición Controlada)"
            color_res2 = "#64748b"
        elif loss_income <= q75:
            loss_text = f"${loss_income:,.2f} (Exposición Moderada)"
            color_res2 = "#d97706"
        else:
            loss_text = f"${loss_income:,.2f} (Exposición Crítica)"
            color_res2 = "#b91c1c"
        
        if prob_fail <= 25.0:
            factor = prob_fail / 25
            hue = int(120 - (factor * 60))
            color_res1 = f"hsl({hue}, 100%, 50%)"
            prob_fail_text = f"{prob_fail:.1f}% (Tolerable)"
            action_text = "Aprobación automática y liberación inmediata de guía logística: sin fricción comercial."                  
        elif 25.0 < prob_fail <= 40.0:
            factor = (prob_fail - 25) / 25
            hue = int(60 - (factor * 60))
            color_res1 = f"hsl({hue}, 100%, 50%)"
            prob_fail_text = f"{prob_fail:.1f}% (Preventivo)"
            if loss_income >= q75:
                action_text = "Validación preventiva prioritaria: confirmación automática por WhatsApp/Email antes del picking."
            else:
                action_text = "Flujo estándar con alerta de monitoreo en tránsito: no requiere intervención manual."
        elif 40.0 < prob_fail <= 70.0:
            factor = (prob_fail - 40) / 25
            lightness = int(50 - (factor * 15))
            color_res1 = f"hsl(0, 100%, {lightness}%)"
            prob_fail_text = f"{prob_fail:.1f}% (Crítico)"
            if loss_income >= q50 or discount_ratio > 0.15:
                action_text = "Auditoría comercial obligatoria: retener despacho hasta confirmar pago, stock y datos del comprador."
            else:
                action_text = "Verificación automatizada de doble factor (OTP/Email) antes de asignar transporte."
        else:
            factor = (prob_fail - 70) / 25
            lightness = int(35 - (factor * 20))
            color_res1 = f"hsl(0, 100%, {lightness}%)"
            prob_fail_text = f"{prob_fail:.1f}% (Bloqueo Preventivo)"
            if loss_income >= q75:
                action_text = "Bloqueo de despacho inmediato y contacto ejecutivo. Exigir pago anticipado verificado o cambio a envío estándar."
            else:
                action_text = "Cancelación preventiva / re-cotización automática para evitar costos de logística inversa y flete fallido."

        style_res1 = {"color":color_res1}
        style_res2 = {"color":color_res2}
              
        new_row = {
            "Days for shipment (scheduled)": int(var_1),
            "Product Price": float(var_2),
            "Discount Ratio": float(var_3),
            "Order Region": str(var_4),
            "Category Name": str(var_5),
            "Shipping Mode": str(var_6),
            "Fail Risk": prob_fail_text
        }
        table_data.append(new_row)

        discount_ratio = [0.0, 0.05, 0.10, 0.15, 0.20]
        tags_discount_ratio = ["0%", "5%", "10%", "15%", "20%"]
        df_simulation = pd.concat([new_object] * len(discount_ratio), ignore_index=True)
        df_simulation["Discount Ratio"] = discount_ratio
         
        df_simulation_processed = preprocess_pipeline.transform(df_simulation)
        df_simulation_processed = pd.DataFrame(df_simulation_processed, columns=feature_names)
        probs_fail = bagging_knn.predict_proba(df_simulation_processed)[:, 0] * 100  

        bars_colors = []
        for p in probs_fail:
            if p <= 25:
                factor = p / 25
                hue = int(120 - (factor * 60))
                color_res = f"hsl({hue}, 100%, 50%)"
                bars_colors.append(color_res)  
            elif p <= 40:
                factor = (p - 25) / 25
                hue = int(60 - (factor * 60))
                color_res = f"hsl({hue}, 100%, 50%)"
                bars_colors.append(color_res)  
            elif p <= 70:
                factor = (p - 40) / 25
                lightness = int(50 - (factor * 15))
                color_res = f"hsl(0, 100%, {lightness}%)"
                bars_colors.append(color_res)  
            else:
                factor = (p - 70) / 25
                lightness = int(35 - (factor * 20))
                color_res = f"hsl(0, 100%, {lightness}%)"
                bars_colors.append(color_res)
               
        fig_what_if = go.Figure(
            go.Bar(
                x=tags_discount_ratio,
                y=probs_fail,
                marker_color=bars_colors,
                text=[f"{p:.1f}%" for p in probs_fail],
                textposition="outside"
            )
        )

        fig_what_if.add_hline(
            y=40, 
            line_dash="dash", 
            line_color="#7f8c8d", 
            annotation_text="Umbral Crítico (40%)",
            annotation_position="top right"
        )

        fig_what_if.update_layout(
            title="Simulación What-If: Riesgo según Ratio de Descuento",
            yaxis_title="Probabilidad de Fracaso (%)",
            yaxis_range=[0, 105],
            xaxis_title="",
            margin=dict(l=20, r=20, t=45, b=20),
            height=260,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        
    return fig_what_if, prob_fail_text, style_res1, loss_text, style_res2, action_text, table_data

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run_server(host='0.0.0.0', port=port)
