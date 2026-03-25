# Phân Tích Thị Trường Tuyển Dụng IT tại Việt Nam qua Dữ Liệu TopCV

> **ADY201m — Data Analytics | FPT University**
> Thành viên: Phạm Hoàng Hải, Phạm Tiến Đạt | Giảng viên: Đỗ Thái Giang

## 1. Giới Thiệu

Dự án thu thập và phân tích dữ liệu tuyển dụng ngành IT từ [TopCV](https://www.topcv.vn/viec-lam) — nền tảng tuyển dụng trực tuyến hàng đầu Việt Nam. Mục tiêu:
- Phân tích xu hướng thị trường tuyển dụng IT (mức lương, công nghệ, thành phố)
- Xây dựng mô hình Machine Learning dự đoán mức lương
- Cung cấp insight hữu ích cho người tìm việc và nhà tuyển dụng

## 2. Phương Pháp

Quy trình tuân theo phương pháp luận **CRISP-DM**:

```
Data Collection → Data Preprocessing → EDA → Modeling → Evaluation
 (Web Scraping)    (Cleaning, FE)     (Stats)  (5 ML)    (MAE,R²)
```

## 3. Dataset

| Thông tin | Chi tiết |
|-----------|----------|
| Nguồn | TopCV.vn |
| Số lượng | 500 tin tuyển dụng IT |
| Công ty | 141 công ty |
| Thành phố | 11 thành phố |
| Features | 42 (sau feature engineering) |
| Target | salary_max (triệu VND) |

## 4. Kết Quả Chính

### EDA & Statistical Tests
- **Shapiro-Wilk**: Salary phân phối KHÔNG chuẩn (p = 0.016)
- **ANOVA**: Khác biệt lương giữa cấp bậc CÓ ý nghĩa (F = 48.12, p < 0.001)
- **Pearson**: Kinh nghiệm vs lương có tương quan mạnh (r = 0.639)

### Model Comparison

| Model | MAE | RMSE | R² | CV-R² |
|-------|-----|------|----|-------|
| Linear Regression | 7.80 | 9.99 | 0.470 | 0.466 |
| Ridge Regression | 7.71 | 9.83 | 0.487 | 0.469 |
| **Lasso Regression ★** | **7.29** | **9.08** | **0.561** | **0.499** |
| Random Forest | 7.50 | 10.45 | 0.419 | 0.504 |
| Gradient Boosting | 7.91 | 11.81 | 0.259 | 0.444 |

**Best model**: Lasso Regression (R² = 0.561, MAE cải thiện 37.9% so với baseline)

## 5. Cấu Trúc Dự Án

```
scraping-topcv/
├── src/                          # Source code (web scraper)
│   ├── main.py                   # Entry point
│   ├── requirements.txt          # Scraper dependencies
│   └── utils/
│       ├── processors.py         # Web scraping logic
│       └── database.py           # SQLite persistence
├── notebooks/                    # Jupyter notebooks
│   ├── figures/                  # Generated EDA plots (10 charts)
│   ├── Preprocessing SQLite.ipynb
│   ├── Matplotlib.ipynb
│   └── Salary_Max_Prediction.ipynb
├── data/
│   └── topcv.db                  # SQLite database (jobs, cleaned_jobs, model_jobs)
├── docs/
│   ├── Final_Report_ADY201m.docx # Formal project report
│   └── Presentation_ADY201m.pptx # Presentation slides (15 slides)
├── analysis_pipeline.py          # Full analysis pipeline (EDA + Modeling)
├── requirements.txt              # All Python dependencies
└── README.md                     # This file
```

## 6. Cài Đặt & Chạy

```bash
# Clone repository
git clone https://github.com/Therockycloud/ADY201m.git
cd ADY201m

# Tạo virtual environment
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirements.txt

# Chạy analysis pipeline (EDA + Modeling)
python analysis_pipeline.py

# Hoặc chạy web scraper riêng
cd src && python main.py
```

## 7. Công Cụ Sử Dụng

| Công cụ | Phiên bản | Mục đích |
|---------|-----------|----------|
| Python | 3.12+ | Ngôn ngữ chính |
| BeautifulSoup4 | 4.12+ | Web scraping |
| Pandas / NumPy | 2.1+ / 1.24+ | Data processing |
| Scikit-learn | 1.3+ | Machine Learning |
| Matplotlib / Seaborn | 3.7+ / 0.13+ | Visualization |
| SciPy | — | Statistical tests |
| SQLite3 | Built-in | Database |

## 8. Phân Công Công Việc

| Thành viên | Vai trò | Nhiệm vụ |
|------------|---------|-----------|
| Phạm Hoàng Hải | Project Lead / Developer | Web scraper, data pipeline, EDA, report |
| Phạm Tiến Đạt | Data Analyst / ML Engineer | Preprocessing, modeling, evaluation, slides |

## 9. License

Dự án này được thực hiện cho mục đích học thuật tại FPT University.
