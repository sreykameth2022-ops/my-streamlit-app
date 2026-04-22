import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PurchaseIQ – Social Network Ad Predictor",
    page_icon="🛍️",
    layout="wide"
)

# ── Load & Train Model (cached so it only runs once) ─────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv("Social_Network_Ads.csv")
    X = df[["Age", "EstimatedSalary"]].values
    y = df["Purchased"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test  = sc.transform(X_test)
    clf = LogisticRegression(random_state=0)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return clf, sc, X_test, y_test, y_pred, df

clf, sc, X_test, y_test, y_pred, df = load_model()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🛍️ PurchaseIQ")
st.sidebar.markdown("**Social Network Ad Predictor**")
st.sidebar.markdown("---")

page = st.sidebar.selectbox("Select Page", ["🏠 Home", "📊 EDA", "🤖 Predict", "💬 Feedback"])

st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset Info")
st.sidebar.markdown(f"- **Records:** {len(df)}")
st.sidebar.markdown(f"- **Features:** Age, Salary")
st.sidebar.markdown(f"- **Model:** Logistic Regression")
st.sidebar.markdown(f"- **Accuracy:** {accuracy_score(y_test, y_pred)*100:.1f}%")

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Stats")
st.sidebar.metric("Purchase Rate", f"{df['Purchased'].mean()*100:.1f}%")
st.sidebar.metric("Avg Age", f"{df['Age'].mean():.1f} yrs")
st.sidebar.metric("Avg Salary", f"${df['EstimatedSalary'].mean():,.0f}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🛍️ PurchaseIQ")
    st.subheader("Social Network Ad Purchase Predictor — Logistic Regression")
    st.markdown("---")

    st.markdown("""
    Welcome! This machine learning web application predicts whether a social network user
    will **purchase a product** based on their **age** and **estimated salary**.

    The model is trained using **Logistic Regression** on the *Social Network Ads* dataset
    with **400 records** and achieves **89% accuracy** on the test set.
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📋 Total Records", "400")
    col2.metric("🛍️ Purchased", f"{df['Purchased'].sum()}")
    col3.metric("🎯 Accuracy", f"{accuracy_score(y_test, y_pred)*100:.1f}%")
    col4.metric("📈 Purchase Rate", f"{df['Purchased'].mean()*100:.1f}%")

    st.markdown("---")
    st.markdown("### How to Use This App")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.info("**📊 EDA**\n\nExplore the dataset with charts and statistics to understand patterns.")
    with col_b:
        st.info("**🤖 Predict**\n\nEnter age & salary in the sidebar to get an instant purchase prediction.")
    with col_c:
        st.info("**💬 Feedback**\n\nRate the app and share your thoughts to help us improve.")

    st.markdown("---")
    st.markdown("### Model Performance Summary")
    cm = confusion_matrix(y_test, y_pred)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Not Buy", "Buy"],
                    yticklabels=["Not Buy", "Buy"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
        plt.close()
    with col2:
        st.markdown("**Classification Report**")
        report = classification_report(y_test, y_pred, target_names=["Not Purchase", "Purchase"], output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(2)
        st.dataframe(report_df)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    st.subheader("Understanding the Social Network Ads Dataset")
    st.markdown("---")

    # Raw data preview
    with st.expander("🔍 Preview Raw Dataset"):
        st.dataframe(df.head(10))
        st.markdown(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    st.markdown("### Descriptive Statistics")
    st.dataframe(df.describe().round(2))
    st.markdown("---")

    col1, col2 = st.columns(2)

    # Age distribution
    with col1:
        st.markdown("**Age Distribution by Purchase**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        df[df["Purchased"] == 0]["Age"].plot(kind="hist", bins=15, alpha=0.6,
                                              color="#e74c3c", label="Not Purchased", ax=ax)
        df[df["Purchased"] == 1]["Age"].plot(kind="hist", bins=15, alpha=0.6,
                                              color="#2ecc71", label="Purchased", ax=ax)
        ax.set_xlabel("Age")
        ax.set_ylabel("Count")
        ax.legend()
        ax.set_title("Age Distribution")
        st.pyplot(fig)
        plt.close()

    # Salary distribution
    with col2:
        st.markdown("**Salary Distribution by Purchase**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        df[df["Purchased"] == 0]["EstimatedSalary"].plot(kind="hist", bins=15, alpha=0.6,
                                                          color="#e74c3c", label="Not Purchased", ax=ax)
        df[df["Purchased"] == 1]["EstimatedSalary"].plot(kind="hist", bins=15, alpha=0.6,
                                                          color="#2ecc71", label="Purchased", ax=ax)
        ax.set_xlabel("Estimated Salary ($)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.set_title("Salary Distribution")
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    col3, col4 = st.columns(2)

    # Scatter plot
    with col3:
        st.markdown("**Age vs Salary — Scatter Plot**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        colors = df["Purchased"].map({0: "#e74c3c", 1: "#2ecc71"})
        ax.scatter(df["Age"], df["EstimatedSalary"], c=colors, alpha=0.6, edgecolors="white", linewidth=0.3)
        ax.set_xlabel("Age")
        ax.set_ylabel("Estimated Salary ($)")
        ax.set_title("Age vs Salary")
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor="#2ecc71", label="Purchased"),
                           Patch(facecolor="#e74c3c", label="Not Purchased")]
        ax.legend(handles=legend_elements)
        st.pyplot(fig)
        plt.close()

    # Purchase rate by age group
    with col4:
        st.markdown("**Purchase Rate by Age Group**")
        df["AgeGroup"] = pd.cut(df["Age"], bins=[17, 25, 33, 41, 49, 60],
                                 labels=["18–25", "26–33", "34–41", "42–49", "50–60"])
        age_rate = df.groupby("AgeGroup", observed=True)["Purchased"].mean() * 100
        fig, ax = plt.subplots(figsize=(5, 3.5))
        age_rate.plot(kind="bar", color="#3498db", ax=ax, rot=0)
        ax.set_xlabel("Age Group")
        ax.set_ylabel("Purchase Rate (%)")
        ax.set_title("Purchase Rate by Age Group")
        for i, v in enumerate(age_rate):
            ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    col_a, col_b, col_c = st.columns(3)
    col_a.success("📈 **Age Effect**\nUsers aged 42+ purchase at a much higher rate than younger users.")
    col_b.success("💰 **Salary Effect**\nHigher salary groups show significantly more purchases.")
    col_c.success("🔗 **Combined Power**\nAge + Salary together allow 89% prediction accuracy.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Predict":
    st.title("🤖 Purchase Prediction")
    st.subheader("Enter user details below to predict whether they will purchase")
    st.markdown("---")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Input Parameters")
    age_input    = st.sidebar.slider("Age", min_value=18, max_value=60, value=30)
    salary_input = st.sidebar.slider("Estimated Salary ($)", min_value=15000,
                                      max_value=150000, step=1000, value=70000)
    predict_btn  = st.sidebar.button("🤖 Predict", use_container_width=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### Your Input")
        st.markdown(f"- **Age:** {age_input} years")
        st.markdown(f"- **Estimated Salary:** ${salary_input:,}")

    if predict_btn:
        input_scaled = sc.transform([[age_input, salary_input]])
        prediction   = clf.predict(input_scaled)[0]
        probability  = clf.predict_proba(input_scaled)[0]

        with col2:
            st.markdown("### Prediction Result")
            if prediction == 1:
                st.success(f"✅ **This user WILL purchase the product!**")
                st.metric("Purchase Probability", f"{probability[1]*100:.1f}%")
            else:
                st.error(f"❌ **This user will NOT purchase the product.**")
                st.metric("Purchase Probability", f"{probability[1]*100:.1f}%")

        st.markdown("---")
        st.markdown("### Probability Breakdown")
        prob_df = pd.DataFrame({
            "Outcome":     ["Will NOT Purchase", "Will Purchase"],
            "Probability": [probability[0], probability[1]]
        })
        fig, ax = plt.subplots(figsize=(6, 2.5))
        colors = ["#e74c3c", "#2ecc71"]
        bars = ax.barh(prob_df["Outcome"], prob_df["Probability"], color=colors)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.set_title("Prediction Probability")
        for bar, val in zip(bars, prob_df["Probability"]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val*100:.1f}%", va="center", fontsize=11)
        st.pyplot(fig)
        plt.close()

        st.markdown("---")
        st.markdown("### 📌 Why this prediction?")
        if prediction == 1:
            st.info(f"""
            The model predicts a **purchase** because the combination of age **{age_input}**
            and salary **${salary_input:,}** matches patterns from users who bought the product.
            Logistic regression assigns a probability of **{probability[1]*100:.1f}%** to this outcome,
            which is above the 50% decision threshold.
            """)
        else:
            st.info(f"""
            The model predicts **no purchase** because the combination of age **{age_input}**
            and salary **${salary_input:,}** is more similar to users who did not buy.
            The purchase probability is only **{probability[1]*100:.1f}%**, below the 50% threshold.
            """)
    else:
        with col2:
            st.info("👈 Set the sliders in the sidebar and click **Predict** to see the result.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: FEEDBACK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💬 Feedback":
    st.title("💬 User Feedback")
    st.subheader("Help us improve this application")
    st.markdown("---")

    with st.form("feedback_form"):
        st.markdown("### How would you rate this app?")
        rating = st.radio("Rating", ["⭐ 1 – Poor", "⭐⭐ 2 – Fair", "⭐⭐⭐ 3 – Good",
                                      "⭐⭐⭐⭐ 4 – Great", "⭐⭐⭐⭐⭐ 5 – Excellent"], horizontal=True)
        st.markdown("### What did you like?")
        liked = st.text_area("Positive feedback", placeholder="e.g. The EDA charts were really helpful!")
        st.markdown("### What can be improved?")
        improve = st.text_area("Suggestions", placeholder="e.g. Add more features to the prediction...")
        st.markdown("### Your name (optional)")
        name = st.text_input("Name", placeholder="e.g. Sreyka")
        submitted = st.form_submit_button("Submit Feedback 🚀")

    if submitted:
        st.balloons()
        st.success(f"🎉 Thank you{' ' + name if name else ''}! Your feedback has been submitted.")
        st.markdown(f"""
        **Your rating:** {rating}
        **What you liked:** {liked if liked else '—'}
        **Suggestions:** {improve if improve else '—'}
        """)
