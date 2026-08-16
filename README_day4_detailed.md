# 🚚 Supply Chain Performance & Delivery Risk Intelligence

## Operational Analytics, Statistical Evidence, and Late-Delivery Risk Prediction

An end-to-end **Data Science and Machine Learning project** that analyzes supply chain performance, identifies operational delivery-risk patterns, and develops a predictive model to support data-driven operational decisions.

The project follows a complete analytical workflow:

**Business Problem → Data Quality → EDA → Statistical Testing → Leakage Detection → Feature Selection → Machine Learning → Explainability → Decision Support**

---

## 🎯 Business Problem

Late deliveries can affect customer satisfaction, operational reliability, and downstream business performance.

This project is designed to answer:

> **Where is late-delivery risk concentrated, which operational characteristics are associated with that risk, and can high-risk orders be identified before the delivery outcome is known?**

### Key Business Questions

- How large is the late-delivery problem?
- Which shipping modes have the highest operational risk?
- Does geography materially differentiate delivery risk?
- Do products, departments, or customer segments contribute meaningfully to late-delivery risk?
- How does delivery risk relate to commercial value?
- Which variables show statistically meaningful associations with late delivery?
- Can machine learning predict late-delivery risk without using post-delivery information?
- Which features drive the final model?

---

# 📊 1. Dataset Understanding

The project uses the **DataCo Smart Supply Chain Dataset**.

### Available files

```text
DataCoSupplyChainDataset.csv
DescriptionDataCoSupplyChain.csv
tokenized_access_logs.csv
```

### Role of each file

**`DataCoSupplyChainDataset.csv`**  
Primary transaction-level dataset used for analysis and modeling.

**`DescriptionDataCoSupplyChain.csv`**  
Data dictionary used to validate field definitions and business meaning.

**`tokenized_access_logs.csv`**  
Access-log dataset containing product, category, date, time, department, IP, and URL information. It is kept separate because no reliable relational key was established with the transaction table.

### Initial dataset size

- **180,519 rows**
- **53 columns**

The dataset contains information covering:

- Orders
- Products
- Categories
- Departments
- Customers
- Customer segments
- Markets
- Regions
- Shipping modes
- Sales
- Discounts
- Profit
- Delivery status
- Shipping schedules

### Why this dataset?

The dataset supports both sides of the project:

**Business Intelligence**
→ sales, profit, products, markets, regions

**Operational Analytics**
→ shipping mode, scheduled delivery, delivery risk

**Machine Learning**
→ late-delivery risk prediction

This makes it possible to move from descriptive analysis to predictive decision support within a single business case.

---

# 🧹 2. Data Quality Assessment

Before analyzing the data, a structured quality audit was performed.

### Findings

- **180,519 observations**
- **53 original columns**
- **0 duplicate rows**
- `Product Description` → **100% missing**
- `Order Zipcode` → approximately **86.24% missing**
- Several low-volume columns contained a small number of missing observations

### Cleaning decision

Nine unnecessary or inappropriate variables were removed, reducing the feature space:

```text
53 columns → 44 columns
```

while preserving:

```text
180,519 rows
```

### Insight

> **The initial cleaning reduced noise and privacy exposure without removing any transaction records.**

This is important because the project does not trade away large portions of the dataset merely to simplify preprocessing.

---

# 🔐 3. Data Governance & Privacy Screening

The raw dataset contains customer-identifying fields including:

- Customer Email
- Customer Fname
- Customer Lname
- Customer Password
- Customer Street
- Customer Zipcode
- Customer Id

These attributes are not required to explain delivery risk.

They were therefore excluded from analytical and predictive workflows.

### Insight

> **The model is designed around operational and business-relevant information rather than customer-identifying data.**

This improves both privacy posture and model interpretability.

---

# 🎯 4. Target Definition

The primary machine learning target is:

```text
Late_delivery_risk
```

According to the supplied data dictionary:

```text
1 = Late
0 = Not Late
```

### Target distribution

| Outcome | Orders | Share |
|---|---:|---:|
| Not Late | 81,542 | **45.17%** |
| Late Risk | 98,977 | **54.83%** |
| **Total** | **180,519** | **100%** |

### Insight

More than half of the orders are classified as having late-delivery risk.

> **Late delivery is therefore a material operational problem in this dataset, not a rare exception.**

The target distribution is also not severely imbalanced, so the project does not rely on aggressive synthetic oversampling as a default strategy.

---

# 🚚 5. Delivery Performance Analysis

## 5.1 Historical Delivery Status

| Delivery Status | Orders |
|---|---:|
| **Late delivery** | **98,977** |
| Advance shipping | 41,592 |
| Shipping on time | 32,196 |
| Shipping canceled | 7,754 |

### Insight

`Late delivery` is the largest historical delivery-status category.

This provides an operational baseline:

> **The business has a significant delivery-reliability issue that requires deeper segmentation.**

---

# 🚚 5.2 Shipping Mode — Dominant Operational Signal

Shipping mode is where the largest difference appears.

| Shipping Mode | Orders | Late-Delivery Risk |
|---|---:|---:|
| **First Class** | 27,814 | **95.32%** |
| **Second Class** | 35,216 | **76.63%** |
| Same Day | 9,737 | **45.74%** |
| Standard Class | 107,752 | **38.07%** |

### Analytical insight

The gap between First Class and Standard Class is approximately:

**57.25 percentage points**

First Class is therefore not simply “slightly worse”.

> **It is a fundamentally different risk segment in the historical data.**

The effect remains when the analysis is repeated across regions:

| Shipping Mode | Min Regional Risk | Median Regional Risk | Max Regional Risk |
|---|---:|---:|---:|
| First Class | **92.39%** | **95.50%** | **100.00%** |
| Second Class | 68.00% | 76.76% | 86.32% |
| Same Day | 20.31% | 45.75% | 56.00% |
| Standard Class | 28.82% | 38.10% | 42.86% |

### Business interpretation

This suggests that the high First Class risk is not confined to a single destination.

> **Shipping configuration is the strongest observable operational signal identified during EDA.**

However, this is an observed association, not proof that shipping mode itself causes late delivery.

---

# 🌍 5.3 Regional Risk

Regional risk showed much smaller variation.

Examples:

| Region | Late-Delivery Risk |
|---|---:|
| Central Africa | **57.96%** |
| South Asia | 56.27% |
| East Africa | 55.94% |
| Western Europe | 55.85% |
| Canada | **48.80%** |

### Insight

Most regions fall within a relatively narrow range.

Compared with the large shipping-mode gap:

```text
Shipping Mode → ~57 percentage-point spread
Region        → ~9 percentage-point spread
```

> **Region provides operational context, but it is much weaker than shipping mode as a differentiator of delivery risk.**

---

# 📦 5.4 Product Category

Product categories also show limited separation.

Examples:

| Category | Orders | Late Risk |
|---|---:|---:|
| Cleats | 24,551 | 54.97% |
| Fishing | 17,325 | 54.93% |
| Women's Apparel | 21,035 | 54.56% |
| Electronics | 3,156 | 56.08% |
| Cameras | 592 | 58.11% |

### Insight

Most categories cluster around roughly **54%–57%** late-delivery risk.

This is much narrower than the shipping-mode variation.

> **Product category is more useful for commercial context than as a primary late-delivery driver.**

This is an important negative finding: not every commercially meaningful variable is necessarily a strong operational predictor.

---

# 🏢 5.5 Department

Department-level risk also shows limited separation.

| Department | Orders | Late Risk | Sales |
|---|---:|---:|---:|
| Pet Shop | 492 | **58.94%** | 41.5K |
| Outdoors | 9,686 | 55.49% | 1.25M |
| Technology | 1,465 | 55.02% | 1.04M |
| Golf | 33,220 | 54.78% | 4.61M |
| **Fan Shop** | **66,861** | 54.77% | **17.11M** |

### Insight

The spread between the highest and lowest department risk is only about **4.5 percentage points**.

> **Department provides segmentation context but does not show a strong standalone delivery-risk separation.**

---

# 👤 5.6 Customer Segment

| Segment | Orders | Late Risk | Sales |
|---|---:|---:|---:|
| Home Office | 32,226 | 55.07% | 6.52M |
| Consumer | 93,504 | 54.81% | **19.10M** |
| Corporate | 54,789 | 54.72% | 11.17M |

### Insight

The highest and lowest segment differ by only about **0.35 percentage points**.

> **Customer segment has little discriminatory value for late-delivery risk at the descriptive level.**

It remains useful for business profiling but should not be treated as a dominant operational driver.

---

# 💰 6. Sales & Profitability Analysis

Operational risk was evaluated alongside commercial value.

### High-sales categories

| Category | Sales | Profit Margin |
|---|---:|---:|
| **Fishing** | **6.93M** | 10.91% |
| Cleats | 4.43M | 11.16% |
| Camping & Hiking | 4.12M | 10.38% |
| Cardio Equipment | 3.69M | 10.37% |
| Women's Apparel | 3.15M | 11.13% |

### Insight

The category with the highest sales is not automatically the category with the strongest margin or highest delivery risk.

For example:

- Fishing → **6.93M sales**, 10.91% margin, 54.93% late risk
- Garden → much lower sales, but approximately **12.97% margin**

### Business implication

> **Sales volume, profitability, and operational risk should be evaluated together rather than using revenue as the only measure of category importance.**

A high-value category with moderate operational risk may still deserve operational attention because the business exposure is large.

---

# 📊 7. Business Value vs Operational Risk

The project combines:

- Sales
- Profit
- Profit margin
- Late-delivery risk

to identify whether commercial value and operational risk overlap.

### Key insight

The category-level analysis does **not** show a strong alignment between high sales and high delivery risk.

This leads to a practical prioritization framework:

```text
High Business Value + High Risk
→ Critical operational priority

High Business Value + Lower Risk
→ Protect / monitor

Lower Business Value + High Risk
→ Targeted operational review

Lower Business Value + Lower Risk
→ Lower priority
```

### Why this matters

A supply-chain team should not automatically prioritize the segment with the highest risk percentage.

> **Risk should be considered together with business impact.**

---

# 🧪 8. Statistical Testing

EDA identifies patterns, but statistical testing evaluates whether those patterns have measurable evidence.

Two statistical approaches were used:

- **Mann–Whitney U Test** for numerical variables
- **Chi-square Test of Independence** for categorical variables

Effect sizes were reported together with p-values.

---

# 8.1 Numerical Variables — Mann–Whitney U

| Variable | p-value | Rank-Biserial Effect |
|---|---:|---:|
| **Days for shipment (scheduled)** | **< 0.001** | **0.3968** |
| Order Profit Per Order | 0.2106 | 0.0034 |
| Sales | 0.2289 | 0.0033 |
| Order Item Total | 0.2595 | 0.0031 |
| Order Item Product Price | 0.2803 | 0.0029 |
| Order Item Discount | 0.3674 | 0.0025 |
| Order Item Quantity | 0.8135 | 0.0006 |

### Insight

`Days for shipment (scheduled)` is the only tested numerical feature with a meaningful effect size.

All financial and quantity variables have effect sizes close to zero.

> **Delivery risk appears to be much more closely associated with operational scheduling than with order value or quantity.**

---

# 8.2 Categorical Variables — Chi-Square

| Variable | p-value | Cramér's V |
|---|---:|---:|
| **Shipping Mode** | **< 0.001** | **0.4571** |
| Order Region | < 0.001 | 0.0204 |
| Category Name | 0.7180 | 0.0154 |
| Market | 0.0704 | 0.0069 |
| Department Name | 0.7565 | 0.0061 |
| Customer Segment | 0.5991 | 0.0024 |

### Insight

`Shipping Mode` is clearly dominant.

The next-highest categorical effect, `Order Region`, has a Cramér's V of only **0.0204**.

> **The statistical evidence independently confirms the EDA conclusion that shipping mode is the primary observable categorical signal.**

---

# 🚨 9. Leakage Detection

One of the most important Data Science steps in this project was identifying post-outcome information.

A derived variable was created:

```text
shipping_delay_days =
Days for shipping (real)
-
Days for shipment (scheduled)
```

The relationship with `Late_delivery_risk` was extremely strong:

| Condition | Target Relationship |
|---|---|
| Shipping delay ≤ 0 | **100% Not Late** |
| Shipping delay > 0 | **95.7% Late Risk** |

### Why this matters

`Days for shipping (real)` is actual shipping information.

`Delivery Status` is the historical delivery outcome.

`shipping_delay_days` is derived directly from actual shipping duration.

Using these variables in a forward-looking model would allow the model to access information that is only known after the delivery process has progressed.

### Leakage-safe decision

The following variables were therefore excluded from predictive modeling:

```text
Delivery Status
Days for shipping (real)
shipping_delay_days
shipping date (DateOrders)
```

### Insight

> **Good predictive modeling is not about maximizing accuracy at any cost; it is about making predictions with information that would realistically be available when the decision is made.**

---

# 🤖 10. Machine Learning

The predictive question is:

> **Can we identify late-delivery risk using operational information available before the delivery outcome is known?**

### Candidate features

- Shipping Mode
- Market
- Order Region
- Department Name
- Category Name
- Customer Segment
- Order Item Quantity
- Order Item Discount
- Order Item Product Price
- Order Year
- Order Month
- Order Day of Week
- Order Hour

### Models evaluated

1. Logistic Regression
2. Random Forest

The modeling workflow uses a preprocessing pipeline:

```text
Training Data
     ↓
Numerical Scaling
     +
Categorical One-Hot Encoding
     ↓
Classifier
```

This prevents preprocessing information from the test set leaking into training.

---

# 📈 11. Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 69.68% | **85.00%** | 54.27% | 66.25% | 0.7292 | 0.7990 |
| **Random Forest** | **69.75%** | 84.97% | **54.47%** | **66.38%** | **0.7351** | **0.8044** |

### Model interpretation

Random Forest slightly outperforms Logistic Regression across the primary evaluation metrics.

The difference is small, which is itself an insight:

> **The selected operational features contain relatively structured relationships that can already be modeled reasonably well by a linear baseline.**

### Final model

**Random Forest Classifier**

The model is selected for final deployment because it provides the strongest overall evaluation profile and can capture non-linear interactions.

### Business interpretation

The model identifies approximately **54.47% of late-risk orders** in the selected classification setup while maintaining approximately **84.97% precision**.

This makes the model more useful as a **high-confidence prioritization signal** than as a complete late-delivery prevention system.

---

# 🔍 12. Model Explainability

Random Forest feature importance shows a highly concentrated predictive profile.

| Feature | Importance |
|---|---:|
| **Shipping Mode — Standard Class** | **42.61%** |
| **Shipping Mode — First Class** | **34.86%** |
| **Shipping Mode — Second Class** | **16.19%** |
| Shipping Mode — Same Day | 2.77% |
| Order Item Discount | 0.60% |
| Product Price | 0.23% |
| Quantity | 0.17% |

The four shipping-mode features account for approximately **96% of total feature importance**.

### Insight

This is consistent with:

- EDA
- Shipping-mode risk comparison
- Mann–Whitney results
- Chi-square results
- Cramér's V
- Random Forest feature importance

This consistency is the strongest analytical story in the project.

> **Three independent analytical layers — descriptive analysis, statistical testing, and machine learning — converge on the same operational signal.**

### Important limitation

Feature importance shows how much a variable contributes to model decisions.

It does **not** prove that shipping mode causes late delivery.

---

# 🖥️ 13. Streamlit Decision Support

The project is designed to turn the analysis into an interactive business-facing application.

### Executive Overview

Shows:

- Total orders
- Late-delivery risk
- Sales
- Profit
- Shipping-mode risk
- Key findings

### Operations Explorer

Interactive exploration of:

- Shipping mode
- Region
- Category
- Department
- Customer segment

### Risk Analysis

- Late-risk distribution
- Region × shipping-mode risk
- Business value × operational risk

### Late Delivery Prediction

Users can submit an order profile and receive:

- Predicted late-delivery probability
- Risk classification
- Relevant operational context

### Model Card

Shows:

- Model
- Metrics
- Feature importance
- Interpretation limitations

---

# 📊 14. Key Visualizations

The repository stores the main analytical visuals in:

```text
visualizations/
```

Important visuals include:

1. Overall late-delivery risk
2. Late-delivery risk by shipping mode
3. Regional late-delivery risk
4. Shipping mode × region heatmap
5. Product category risk
6. Top categories by sales
7. Business value vs operational risk
8. Model feature importance

These visualizations are designed to support the analytical narrative rather than simply increase the number of charts.

---

# 💡 15. Business Recommendations

## 1. Review First Class operations

First Class is consistently associated with very high observed late-delivery risk across regions.

Priority areas should include:

- Service-level review
- Routing / fulfillment analysis
- Operational capacity
- Delivery expectations

---

## 2. Investigate the shipping-mode policy itself

Because shipping mode is so strongly associated with the target, the business should investigate whether different shipping modes involve different:

- service-level commitments
- order profiles
- delivery expectations
- fulfillment workflows

The project does **not** conclude that the shipping mode itself causes lateness.

---

## 3. Combine risk with business value

A risk-only ranking can produce misleading priorities.

The most valuable intervention opportunities are potentially:

> **High business value + high operational risk**

rather than simply the highest percentage risk.

---

## 4. Avoid broad product-based interventions

Product category, department, and customer segment showed relatively small separation in late-delivery risk.

Therefore:

> **Do not build broad delivery interventions solely around product or customer segmentation without stronger evidence.**

---

## 5. Use ML as decision support

The predictive model should help operational teams:

```text
Identify risk
    ↓
Prioritize review
    ↓
Investigate context
    ↓
Apply intervention
    ↓
Measure operational outcome
```

The model should not automatically determine operational actions.

---

# ⚠️ 16. Limitations

- The analysis is observational and does not establish causality.
- Shipping mode is extremely strongly associated with the target and may reflect the way the historical risk label was constructed.
- Some operational variables are highly dependent on one another.
- Product/customer segmentation provides relatively weak discrimination in this dataset.
- The model uses historical data and may not represent future operating conditions.
- The predictive system should be validated against real future delivery outcomes before production use.
- Feature importance should not be interpreted as causal evidence.

---

# 🧠 17. Final Analytical Story

The project does not simply conclude:

> "First Class has a high risk."

The complete evidence chain is:

```text
EDA
↓
First Class = 95.32% late risk
↓
Cross-region analysis
↓
First Class median regional risk = 95.50%
↓
Statistical testing
↓
Shipping Mode Cramér's V = 0.4571
↓
Leakage audit
↓
Post-delivery variables removed
↓
Machine Learning
↓
Random Forest PR-AUC = 0.8044
↓
Explainability
↓
~96% feature importance concentrated in Shipping Mode
```

### Final takeaway

> **The strongest operational signal in this dataset is shipping configuration. The project demonstrates how an analyst can move from descriptive patterns to statistical evidence, protect against leakage, build a predictive model, and translate the findings into practical operational decision support.**

---

# 🔄 End-to-End Workflow

```text
Business Problem
        ↓
Data Understanding
        ↓
Data Quality Assessment
        ↓
Privacy & Governance
        ↓
EDA
        ↓
Operational Risk Analysis
        ↓
Statistical Testing
        ↓
Leakage Detection
        ↓
Feature Selection
        ↓
Machine Learning
        ↓
Model Comparison
        ↓
Feature Importance
        ↓
Decision Support
        ↓
Streamlit Deployment
```

---

# 📁 Project Structure

```text
supply-chain-operational-intelligence/
│
├── data/
│   ├── raw/
│   │   ├── DataCoSupplyChainDataset.csv
│   │   ├── DescriptionDataCoSupplyChain.csv
│   │   └── tokenized_access_logs.csv
│   │
│   └── processed/
│
├── notebooks/
│   └── supply_chain_analysis.ipynb
│
├── models/
│   ├── late_delivery_risk_model.pkl
│   └── feature_importance.csv
│
├── visualizations/
│   ├── 01_overall_late_delivery_risk.png
│   ├── 02_late_delivery_risk_by_shipping_mode.png
│   ├── 03_late_delivery_risk_by_region.png
│   ├── 04_shipping_mode_region_heatmap.png
│   ├── 05_late_delivery_risk_by_category.png
│   ├── 06_top_categories_by_sales.png
│   ├── 07_category_value_vs_operational_risk.png
│   └── 08_model_feature_importance.png
│
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 🛠️ Tech Stack

**Programming**
- Python

**Data Analysis**
- Pandas
- NumPy

**Visualization**
- Matplotlib
- Seaborn
- Plotly

**Statistics**
- SciPy
- Mann–Whitney U Test
- Chi-square Test
- Rank-Biserial Effect Size
- Cramér's V

**Machine Learning**
- Scikit-learn
- Logistic Regression
- Random Forest

**Deployment**
- Streamlit
- Joblib

---

# 🚀 Run Locally

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd supply-chain-operational-intelligence
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

---

# 👤 Author

**Naufal Fakhri**

Data Science | Machine Learning | Business Intelligence
