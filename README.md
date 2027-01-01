# Data Science & Prescriptive AI — Repository Index

This repository originally served as a multi-project monorepo and remains active to preserve backward compatibility with existing Streamlit Community Cloud deployments.

Each project has been refactored into its own **standalone repository** with dedicated unit tests, automated GitHub Actions CI, slimmed data artifacts, and updated technical documentation:

| Standalone Repository | Domain & Core Stack | Live Application |
| :--- | :--- | :--- |
| **[tepco-demand-forecasting](https://github.com/MuhamadJuwandi/tepco-demand-forecasting)** | Hourly Kanto electricity load forecasting & peak-shaving simulator (`PyTorch LSTM`, `Prophet`, `Open-Meteo ETL`, `Streamlit`) | [Streamlit App](https://data-science-tepco-demand-forecasting.streamlit.app/) |
| **[equilibrium-x](https://github.com/MuhamadJuwandi/equilibrium-x)** | Prescriptive pricing simulator combining backdoor causal elasticity, copula freight stress-testing, and bimatrix game theory (`DoWhy`, `SDV`, `Nashpy`, `Streamlit`) | [Streamlit App](https://data-science-equillibrium-x.streamlit.app/) |
| **[mal-recommender-hybrid](https://github.com/MuhamadJuwandi/mal-recommender-hybrid)** | Hybrid anime recommendation engine & REST inference service (`TruncatedSVD`, `TF-IDF`, `PyArrow`, `FastAPI`, `Streamlit`) | [Streamlit App](https://data-science-mal-recommender-hybrid.streamlit.app/) |
| **[olist-ecommerce-analytics](https://github.com/MuhamadJuwandi/olist-ecommerce-analytics)** | Relational ETL, order-deduplicated RFM + K-Means customer segmentation, forecasting, and review diagnostics (`Pandas`, `Scikit-Learn`, `Streamlit`) | [Streamlit App](https://data-science-olist-dashboard-project.streamlit.app/) |

> **For code review:** Please inspect the standalone repositories linked above rather than the legacy subdirectories in this archive.
