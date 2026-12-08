import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

st.set_page_config(page_title='Hotel Booking Cancellation Predictor', layout='wide')
st.title('🏨 Hotel Booking Cancellation Predictor')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, 'best_model.pkl')
INFO_FILE = os.path.join(BASE_DIR, 'model_info.json')
DATA_FILE = os.path.join(BASE_DIR, 'hotel_bookings_clean.csv')

# Load model, model info and data
model = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
info = json.load(open(INFO_FILE)) if os.path.exists(INFO_FILE) else None
if os.path.exists(DATA_FILE):
    data = pd.read_csv(DATA_FILE)
elif os.path.exists(DATA_FILE + '.gz'):
    data = pd.read_csv(DATA_FILE + '.gz')      # compressed copy used for online hosting
else:
    data = None

if model is None or info is None or data is None:
    st.error('❌ best_model.pkl, model_info.json or hotel_bookings_clean.csv(.gz) not found')
    st.stop()
st.success('✅ Model and data loaded successfully')

tab1, tab2, tab3, tab4 = st.tabs(['📊 Dashboard', '🔍 Predict cancellation', '🤖 Model', '💡 Recommendations'])

# ---------------------------------------------------------------- Dashboard
with tab1:
    st.header('Booking dashboard')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total bookings', f"{len(data):,}")
    c2.metric('Cancelled', f"{int(data['is_canceled'].sum()):,}")
    c3.metric('Cancellation rate', f"{data['is_canceled'].mean():.1%}")
    c4.metric('Average daily rate', f"€{data['adr'].mean():.0f}")

    hotel_filter = st.multiselect('Hotel', sorted(data['hotel'].unique()), default=sorted(data['hotel'].unique()))
    d = data[data['hotel'].isin(hotel_filter)]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Cancellation rate by hotel (%)')
        st.bar_chart(d.groupby('hotel')['is_canceled'].mean() * 100)
        st.subheader('Cancellation rate by deposit type (%)')
        st.bar_chart(d.groupby('deposit_type')['is_canceled'].mean() * 100)
        st.subheader('Cancellation rate by lead time (%)')
        bands = pd.cut(d['lead_time'], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=['1) 0-7 days', '2) 8-30', '3) 31-90', '4) 91-180', '5) 181-365', '6) 365+'])
        st.bar_chart(d.groupby(bands, observed=True)['is_canceled'].mean() * 100)
    with col2:
        st.subheader('Cancellation rate by market segment (%)')
        st.bar_chart(d.groupby('market_segment')['is_canceled'].mean() * 100)
        st.subheader('Bookings and cancellations by arrival month')
        m = d.groupby('arrival_date_month')['is_canceled'].agg(['count', 'sum'])
        m.columns = ['Bookings', 'Cancelled']
        # number the months so the chart keeps calendar order
        m.index = [f"{info['month_map'][x]:02d} {x[:3]}" for x in m.index]
        st.bar_chart(m.sort_index(), stack=False)
        st.subheader('Cancellation rate by customer type (%)')
        st.bar_chart(d.groupby('customer_type')['is_canceled'].mean() * 100)

# ---------------------------------------------------------------- Prediction
with tab2:
    st.header('Enter booking details')
    opts = lambda c: sorted(data[c].dropna().unique().tolist())

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('**Booking**')
        hotel = st.selectbox('Hotel', opts('hotel'))
        lead_time = st.number_input('Lead time (days)', min_value=0, value=60)
        arrival_date_year = st.selectbox('Arrival year', opts('arrival_date_year'), index=len(opts('arrival_date_year')) - 1)
        arrival_date_month = st.selectbox('Arrival month', list(info['month_map'].keys()), index=6)
        arrival_date_week_number = st.slider('Arrival week number', 1, 53, 27)
        arrival_date_day_of_month = st.slider('Arrival day of month', 1, 31, 15)
        stays_in_weekend_nights = st.number_input('Weekend nights', min_value=0, value=1)
        stays_in_week_nights = st.number_input('Week nights', min_value=0, value=2)
    with col2:
        st.markdown('**Guests and room**')
        adults = st.number_input('Adults', min_value=0, max_value=4, value=2)
        children = st.number_input('Children', min_value=0, value=0)
        babies = st.number_input('Babies', min_value=0, value=0)
        meal = st.selectbox('Meal', opts('meal'))
        reserved_room_type = st.selectbox('Reserved room type', opts('reserved_room_type'))
        assigned_room_type = st.selectbox('Assigned room type', opts('assigned_room_type'))
        adr = st.number_input('Average daily rate (€)', min_value=0.0, value=100.0)
        required_car_parking_spaces = st.number_input('Car parking spaces', min_value=0, value=0)
        total_of_special_requests = st.number_input('Special requests', min_value=0, max_value=5, value=0)
    with col3:
        st.markdown('**Customer and channel**')
        country = st.selectbox('Country', info['top_countries'] + ['Other'])
        market_segment = st.selectbox('Market segment', opts('market_segment'))
        distribution_channel = st.selectbox('Distribution channel', opts('distribution_channel'))
        customer_type = st.selectbox('Customer type', opts('customer_type'))
        deposit_type = st.selectbox('Deposit type', opts('deposit_type'))
        is_repeated_guest = 1 if st.selectbox('Repeated guest?', ['No', 'Yes']) == 'Yes' else 0
        previous_cancellations = st.number_input('Previous cancellations', min_value=0, value=0)
        previous_bookings_not_canceled = st.number_input('Previous bookings not cancelled', min_value=0, value=0)
        booking_changes = st.number_input('Booking changes', min_value=0, value=0)
        agent = st.number_input('Agent ID (0 = no agent)', min_value=0, value=9)
        days_in_waiting_list = st.number_input('Days in waiting list', min_value=0, value=0)

    input_df = pd.DataFrame([{
        'hotel': hotel, 'lead_time': lead_time, 'arrival_date_year': arrival_date_year,
        'arrival_date_month': arrival_date_month, 'arrival_date_week_number': arrival_date_week_number,
        'arrival_date_day_of_month': arrival_date_day_of_month,
        'stays_in_weekend_nights': stays_in_weekend_nights, 'stays_in_week_nights': stays_in_week_nights,
        'adults': adults, 'children': children, 'babies': babies, 'meal': meal, 'country': country,
        'market_segment': market_segment, 'distribution_channel': distribution_channel,
        'is_repeated_guest': is_repeated_guest, 'previous_cancellations': previous_cancellations,
        'previous_bookings_not_canceled': previous_bookings_not_canceled,
        'reserved_room_type': reserved_room_type, 'assigned_room_type': assigned_room_type,
        'booking_changes': booking_changes, 'deposit_type': deposit_type, 'agent': agent,
        'days_in_waiting_list': days_in_waiting_list, 'customer_type': customer_type, 'adr': adr,
        'required_car_parking_spaces': required_car_parking_spaces,
        'total_of_special_requests': total_of_special_requests,
    }])

    st.subheader('Input Preview')
    st.dataframe(input_df)

    if st.button('🔍 Predict Cancellation'):
        # Same preprocessing as training
        X_pred = input_df.copy()
        X_pred['arrival_date_month'] = X_pred['arrival_date_month'].map(info['month_map'])
        X_pred['country'] = np.where(X_pred['country'].isin(info['top_countries']), X_pred['country'], 'Other')
        X_pred = pd.get_dummies(X_pred, columns=info['categorical_cols'],
                                prefix=info['categorical_cols'], dtype=int)
        X_pred = X_pred.reindex(columns=info['feature_columns'], fill_value=0)

        pred = model.predict(X_pred)[0]
        prob = model.predict_proba(X_pred)[0][1]

        st.metric('Estimated probability of cancellation', f'{prob:.1%}')
        st.progress(float(prob))
        if pred == 1:
            st.error(f'⚠️ Prediction: LIKELY TO CANCEL (Prob: {prob:.2f})')
        else:
            st.success(f'✅ Prediction: LIKELY TO STAY (Prob: {prob:.2f})')

# ---------------------------------------------------------------- Model
with tab3:
    st.header('Selected model')
    st.write(f"**Model:** {info['model_name']}")
    st.write('Performance on the real test set:')
    mc = st.columns(len(info['metrics']))
    for c, (k, v) in zip(mc, info['metrics'].items()):
        c.metric(k, f'{v:.3f}')

# ---------------------------------------------------------------- Recommendations
with tab4:
    st.header('Recommendations for reservation managers')
    # Write your own recommendations below, based on your results
    RECOMMENDATIONS = [
        "Use the model's probability for controlled overbooking. Score every incoming booking; only add an overbooking allowance for rooms whose booking scores 0.7+ cancellation probability. Plan occupancy as the sum of (1 − cancellation probability) across bookings rather than treating every booking as certain.",
        'Tighten terms on long lead-time bookings. Lead time is the strongest driver of cancellation. Bookings made 6+ months ahead cancel ~39% of the time vs. ~8.4% for bookings made within a week. Require a deposit for bookings made 90+ days out and reconfirm them 30 days before arrival.',
        'Shift demand from online travel agents to direct booking. Online TA bookings cancel at 35.2% vs. 14.7% for direct bookings. Offer perks for booking direct (best rate, free breakfast, upgrade) and negotiate stricter cancellation windows with online agencies.',
        'Engage guests before arrival. Guests who request parking almost never cancel, and the cancellation rate drops from ~33% (no special requests) to ~6% (5 special requests). Send pre-arrival messages inviting parking/room preferences — an engaged guest is far less likely to cancel.',
        'Review "Non Refund" group/agency blocks. These cancel 94.6% of the time — mostly group bookings made through agents far in advance. Treat them as tentative inventory, request a names list from the agent, and release unconfirmed rooms early.',
        'Watch the home market and the City Hotel specifically. Portugal-origin guests cancel at 34.9% vs. 23.7% for other countries, and City Hotel bookings cancel at 29.8% vs. 23.3% for the Resort Hotel. Apply the deposit/reconfirmation rules above first to these segments.',
        "Train on real data — don't substitute synthetic data for it. Models trained only on SDV synthetic data were barely better than guessing (recall below 2%), because GaussianCopula lost the real relationship between booking features and cancellation. Use synthetic data for pipeline testing and safe data sharing, not for training the cancellation model itself.",
    ]
    for i, r in enumerate(RECOMMENDATIONS, 1):
        st.markdown(f'{i}. {r}')
