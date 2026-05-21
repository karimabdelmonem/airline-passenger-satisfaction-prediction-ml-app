import streamlit as st
import pandas as pd
import joblib

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = 'Airline Satisfaction',
    page_icon  = '✈️',
    layout     = 'wide',
    initial_sidebar_state = 'expanded',
)

# ── Dark mode style ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    section[data-testid="stSidebar"] { background-color: #161b22; }
    .result-box {
        padding: 30px; border-radius: 16px;
        text-align: center; font-size: 28px; font-weight: bold;
        margin-top: 20px;
    }
    .satisfied   { background-color: #1a472a; color: #69db7c; border: 2px solid #69db7c; }
    .unsatisfied { background-color: #4a1942; color: #f06595; border: 2px solid #f06595; }
</style>
""", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load(r'C:\Users\User\Desktop\nti_project\models\best_model.pkl')
    scaler  = joblib.load(r'C:\Users\User\Desktop\nti_project\models\scaler.pkl')
    feature_cols = joblib.load(r'C:\Users\User\Desktop\nti_project\models\feature_cols.pkl')
    best_name = joblib.load(r'C:\Users\User\Desktop\nti_project\models\best_model_name.pkl')
    return model, scaler, feature_cols, best_name

model, scaler, FEATURE_COLS, best_name = load_model()

# ── Header ─────────────────────────────────────────────────────────────────
st.title('Airline Passenger Satisfaction')
st.caption(f'Model: **{best_name}**')
st.divider()

# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR — Inputs
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header('Passenger Info')

    gender        = st.selectbox('Gender',          ['Male', 'Female'])
    customer_type = st.selectbox('Customer Type',   ['Loyal Customer', 'disloyal Customer'])
    travel_type   = st.selectbox('Type of Travel',  ['Business travel', 'Personal Travel'])
    travel_class  = st.selectbox('Class',           ['Business', 'Eco', 'Eco Plus'])
    age           = st.slider('Age', 5, 90, 35)
    flight_dist   = st.number_input('Flight Distance (miles)', 50, 5000, 500)

    st.divider()
    st.header('⏱️ Delays')
    dep_delay = st.number_input('Departure Delay (min)', 0, 1500, 0)
    arr_delay = st.number_input('Arrival Delay (min)',   0, 1500, 0)

    st.divider()
    st.header('Service Ratings  (0 – 5)')
    wifi         = st.slider('Inflight Wifi Service',            0, 5, 3)
    time_conv    = st.slider('Departure/Arrival Time Convenient',0, 5, 3)
    online_book  = st.slider('Ease of Online Booking',           0, 5, 3)
    gate_loc     = st.slider('Gate Location',                    0, 5, 3)
    food         = st.slider('Food and Drink',                   0, 5, 3)
    boarding     = st.slider('Online Boarding',                  0, 5, 3)
    seat         = st.slider('Seat Comfort',                     0, 5, 3)
    entertain    = st.slider('Inflight Entertainment',           0, 5, 3)
    onboard      = st.slider('On-board Service',                 0, 5, 3)
    legroom      = st.slider('Leg Room Service',                 0, 5, 3)
    baggage      = st.slider('Baggage Handling',                 0, 5, 3)
    checkin      = st.slider('Checkin Service',                  0, 5, 3)
    inflight_svc = st.slider('Inflight Service',                 0, 5, 3)
    clean        = st.slider('Cleanliness',                      0, 5, 3)

    predict_btn = st.button('🚀 Predict', use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# MAIN — Result
# ══════════════════════════════════════════════════════════════════════════
st.subheader('Prediction Result')

if predict_btn:

    # ── Encode categoricals ──────────────────────────────────────────────
    gender_enc  = 1 if gender        == 'Male'             else 0
    cust_enc    = 1 if customer_type == 'Loyal Customer'   else 0
    travel_enc  = 0 if travel_type   == 'Business travel'  else 1
    class_enc   = {'Business': 0, 'Eco': 1, 'Eco Plus': 2}[travel_class]

    # ── Build base row ───────────────────────────────────────────────────
    row = {
        'Gender': gender_enc, 'Customer Type': cust_enc,
        'Age': age, 'Type of Travel': travel_enc, 'Class': class_enc,
        'Flight Distance': flight_dist,
        'Departure Delay in Minutes': dep_delay,
        'Arrival Delay in Minutes': arr_delay,
    }

    # ── Add dummy columns for rating features ────────────────────────────
    rating_map = {
        'Inflight wifi service'              : wifi,
        'Departure/Arrival time convenient'  : time_conv,
        'Ease of Online booking'             : online_book,
        'Gate location'                      : gate_loc,
        'Food and drink'                     : food,
        'Online boarding'                    : boarding,
        'Seat comfort'                       : seat,
        'Inflight entertainment'             : entertain,
        'On-board service'                   : onboard,
        'Leg room service'                   : legroom,
        'Baggage handling'                   : baggage,
        'Checkin service'                    : checkin,
        'Inflight service'                   : inflight_svc,
        'Cleanliness'                        : clean,
    }

    for feat, val in rating_map.items():
        for v in range(6):
            col_name = f'{feat}_{v}'
            row[col_name] = 1 if val == v else 0

    # ── Align with training feature columns ──────────────────────────────
    X = pd.DataFrame([row])
    for c in FEATURE_COLS:
        if c not in X.columns:
            X[c] = 0
    X = X[FEATURE_COLS]

    X_scaled = scaler.transform(X)
    pred     = model.predict(X_scaled)[0]
    proba    = model.predict_proba(X_scaled)[0][pred]

    # ── Show result ──────────────────────────────────────────────────────
    if pred == 1:
        st.markdown(f"""
        <div class="result-box satisfied">
            😊 &nbsp; Satisfied<br>
            <span style="font-size:18px; font-weight:normal;">Confidence: {proba*100:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box unsatisfied">
            😞 &nbsp; Neutral / Dissatisfied<br>
            <span style="font-size:18px; font-weight:normal;">Confidence: {proba*100:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)

else:
    st.info('Fill in the passenger details in the sidebar and press **Predict**.')
