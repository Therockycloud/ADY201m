# SCRIPT THUYẾT TRÌNH — BẢO VỆ ĐỒ ÁN ADY201m

> **Thời lượng**: ~20 phút trình bày + 10 phút Q&A
> **Phân công**: Hải (slides 1-9), Đạt (slides 10-15)

---

## PHẦN 1: TRÌNH BÀY (20 phút)

---

### Slide 1 — Title (30 giây)

> Kính chào thầy/cô và các bạn. Nhóm chúng em xin trình bày đồ án môn ADY201m với đề tài: **"Phân tích thị trường tuyển dụng IT tại Việt Nam qua dữ liệu TopCV"**.
>
> Nhóm gồm 2 thành viên: Phạm Hoàng Hải và Phạm Tiến Đạt, dưới sự hướng dẫn của thầy Đỗ Thái Giang.

---

### Slide 2 — Agenda (30 giây)

> Bài trình bày của chúng em gồm 7 phần chính: bắt đầu từ giới thiệu vấn đề, qua phương pháp luận, thu thập và phân tích dữ liệu, xây dựng mô hình Machine Learning, đến kết quả và kết luận. Chúng em xin đi vào nội dung.

---

### Slide 3 — Vấn Đề Nghiên Cứu (2 phút)

> **Bối cảnh**: Thị trường IT Việt Nam đang phát triển rất nhanh. Theo TopDev 2024, mỗi năm cần 150 đến 200 ngàn nhân lực IT nhưng nguồn cung chỉ đáp ứng khoảng 50%. Điều này tạo ra sự cạnh tranh lớn về mức lương giữa các doanh nghiệp.
>
> TopCV là nền tảng tuyển dụng lớn nhất Việt Nam với hàng chục ngàn tin IT mỗi tháng, là nguồn dữ liệu phản ánh rất tốt nhu cầu thực tế.
>
> **Câu hỏi nghiên cứu** của chúng em gồm 4 câu:
> 1. Mức lương IT phân bố theo thành phố và cấp bậc như thế nào?
> 2. Yếu tố nào ảnh hưởng mạnh nhất đến mức lương?
> 3. Có thể dự đoán mức lương bằng Machine Learning với độ chính xác bao nhiêu?
> 4. Công nghệ nào đang có nhu cầu cao nhất?

---

### Slide 4 — Methodology CRISP-DM (2 phút)

> Chúng em áp dụng phương pháp luận **CRISP-DM** — tiêu chuẩn quốc tế cho các dự án Data Science, gồm 5 bước:
>
> - **Business Understanding**: Xác định 4 câu hỏi nghiên cứu
> - **Data Collection**: Thu thập dữ liệu bằng web scraping từ TopCV
> - **Data Preparation**: Làm sạch, xử lý thiếu, feature engineering — tạo ra 42 features
> - **Modeling**: So sánh 5 thuật toán Machine Learning
> - **Evaluation**: Đánh giá bằng MAE, RMSE, R², và cross-validation
>
> Về **tech stack**: chúng em sử dụng Python với BeautifulSoup cho scraping, Pandas và NumPy cho xử lý dữ liệu, Scikit-learn cho modeling, Matplotlib và Seaborn cho visualization, và SciPy cho kiểm định thống kê. Toàn bộ dữ liệu được lưu trong SQLite.

---

### Slide 5 — Data Collection (2 phút)

> Quy trình scraping: chúng em gửi HTTP GET request đến trang TopCV, dùng BeautifulSoup để parse HTML và trích xuất thông tin từ các job card. Có retry logic 3 lần với exponential backoff, và nghỉ 1.5 giây giữa mỗi request để tránh bị chặn.
>
> Dữ liệu thô được lưu cả JSON cho traceability lẫn SQLite cho phân tích.
>
> **Dataset** cuối cùng: **500 tin tuyển dụng IT** từ **141 công ty** khác nhau, phân bố trên **11 thành phố**. Từ 12 trường gốc, sau feature engineering chúng em có **42 features**. Khoảng 15% dữ liệu lương bị thiếu — đây là thực tế vì nhiều tin "thỏa thuận".

---

### Slide 6 — EDA: Phân Phối (2 phút)

> Đây là phân phối 3 biến chính.
>
> **Salary Max**: trung bình 31.4 triệu, nhưng median thấp hơn, cho thấy phân phối lệch phải — tức có một nhóm nhỏ các vị trí senior/manager có lương rất cao kéo trung bình lên. Kiểm định Shapiro-Wilk xác nhận phân phối **không chuẩn** (p = 0.016).
>
> **Kinh nghiệm**: Đa số yêu cầu 1-3 năm, phù hợp với thị trường cần nhiều junior-mid level.
>
> **Thành phố**: Hà Nội chiếm 42%, HCM 40%, Đà Nẵng 10%. Ba thành phố này chiếm hơn 90% nhu cầu tuyển dụng IT.

---

### Slide 7 — Salary by City & Seniority (2 phút)

> Biểu đồ bên trái cho thấy mức lương trung bình theo thành phố. HN và HCM có mức lương tương đương nhau.
>
> Bên phải là boxplot theo cấp bậc — insight quan trọng nhất: mức lương tăng **rõ rệt** theo seniority. Intern khoảng 3-10 triệu, Junior 8-18, Staff 12-30, Senior 25-55, và Manager có thể lên 60-70 triệu.
>
> Kiểm định **ANOVA** xác nhận sự khác biệt này **có ý nghĩa thống kê** rất mạnh: F = 48.12, p gần bằng 0. Nghĩa là cấp bậc thực sự quyết định mức lương, không phải chỉ ngẫu nhiên.

---

### Slide 8 — Statistical Tests (2 phút)

> Slide này tổng hợp 3 kiểm định thống kê chính:
>
> **Shapiro-Wilk**: xác nhận phân phối lương không chuẩn — cần lưu ý khi chọn mô hình.
>
> **ANOVA** đã nói: cấp bậc ảnh hưởng đáng kể đến lương.
>
> **Pearson Correlation**: r = 0.639, tương quan dương mạnh giữa kinh nghiệm và lương. Mỗi năm kinh nghiệm thêm tương ứng khoảng 5-8 triệu VND tăng lương.
>
> Ma trận tương quan bên trái cho thấy salary_max tương quan gần như hoàn hảo với salary_min (r ≈ 0.97), tức các công ty thường set khoảng lương theo tỷ lệ cố định.

---

### Slide 9 — Exp vs Salary + Tech Demand (1.5 phút)

> Scatter plot trái cho thấy xu hướng tăng tuyến tính của lương theo kinh nghiệm, với trend line khá rõ.
>
> Biểu đồ phải — nhu cầu công nghệ: các công nghệ như Cloud, AI/ML, Data, Java, React có nhu cầu cao nhất. Đặc biệt Cloud và AI/ML cũng có mức lương premium.

---

**(Chuyển cho Đạt)**

---

### Slide 10 — Modeling Setup (2 phút)

> Em xin trình bày phần modeling. Target variable là salary_max, đơn vị triệu VND. Chúng em dùng 30 features bao gồm: 6 biến thành phố, 5 biến seniority, 15 biến tech keyword, cùng exp_min, exp_max, jd_length, và exp_missing.
>
> Dữ liệu: 425 bản ghi có lương hợp lệ. Chia 80/20 cho train/test. Features được chuẩn hóa bằng StandardScaler cho các mô hình tuyến tính.
>
> 5 mô hình so sánh:
> - **Linear Regression**: baseline đơn giản
> - **Ridge** (L2): giảm overfitting bằng cách phạt bình phương hệ số
> - **Lasso** (L1): có khả năng tự động loại bỏ feature không quan trọng
> - **Random Forest**: ensemble dùng nhiều decision trees
> - **Gradient Boosting**: xây cây tuần tự để sửa lỗi

---

### Slide 11 — Model Results (2 phút)

> Kết quả so sánh: **Lasso Regression** đạt kết quả tốt nhất.
>
> - **R² = 0.561** — nghĩa là mô hình giải thích được 56% biến động của lương
> - **MAE = 7.29 triệu** — sai số trung bình khoảng 7.3 triệu VND
> - So với baseline đoán bằng trung bình (MAE = 11.74), Lasso **cải thiện 37.9%**
>
> Tại sao Lasso lại tốt nhất? Vì L1 regularization giúp loại bỏ các feature nhiễu, tập trung vào những yếu tố thực sự quan trọng. Random Forest có CV-R² cao nhất (0.504) nhưng R² trên test thấp hơn, cho thấy có slight overfitting.

---

### Slide 12 — Feature Importance (1.5 phút)

> Feature importance từ Random Forest cho thấy: **exp_min** và **exp_max** là hai yếu tố quan trọng nhất — xác nhận kết quả EDA rằng kinh nghiệm quyết định lương.
>
> **jd_length** — độ dài job description — ranking top 3, cho thấy các vị trí phức tạp (JD dài) thường có lương cao hơn.
>
> Seniority_Senior và seniority_Manager cũng nằm trong top, phù hợp với ANOVA.
>
> Biểu đồ actual vs predicted bên phải: điểm phân tán xung quanh đường perfect prediction, cho thấy mô hình hoạt động ổn ở khoảng 10-40 triệu, nhưng khó đoán chính xác ở mức lương rất cao (>60 triệu).

---

### Slide 13 — Key Insights (1.5 phút)

> 5 key insights chính:
> 1. **Thị trường**: HN + HCM chiếm 82% nhu cầu IT. Đà Nẵng đang nổi lên.
> 2. **Lương**: Tăng rõ rệt theo cấp bậc, từ 3-10M (Intern) đến 30-70M (Manager).
> 3. **Kinh nghiệm**: Tương quan r = 0.639, mỗi năm thêm ≈ 5-8M.
> 4. **Công nghệ**: Cloud, AI/ML có premium salary. Java, React nhu cầu cao nhất.
> 5. **Model**: Lasso đạt R² = 0.561, cải thiện 37.9% MAE so với baseline.

---

### Slide 14 — Limitations & Future Work (1.5 phút)

> **Hạn chế**: Dữ liệu chỉ từ một nền tảng TopCV nên có thể chưa đại diện toàn bộ. 15% thiếu lương có thể gây bias. Không có dữ liệu đàm phán lương thực tế.
>
> **Hướng phát triển**: Mở rộng sang VietnamWorks, LinkedIn. Áp dụng NLP/TF-IDF trên job description để trích xuất skill tự động. Xây web app cho người dùng tra cứu lương. Phân tích time-series theo mùa tuyển dụng. Và thử các mô hình Deep Learning.

---

### Slide 15 — Q&A (30 giây)

> Chúng em xin kết thúc bài trình bày tại đây. Cảm ơn thầy/cô và các bạn đã lắng nghe. Chúng em sẵn sàng trả lời câu hỏi ạ.

---

---

## PHẦN 2: CÂU HỎI BẢO VỆ (Q&A) — Dự Đoán & Chuẩn Bị

---

### Q1: "Tại sao chọn TopCV mà không phải VietnamWorks hay LinkedIn?"

> TopCV là nền tảng lớn nhất Việt Nam với hơn 5 triệu ứng viên. Quan trọng hơn, TopCV hiển thị thông tin lương công khai nhiều hơn các nền tảng khác — VietnamWorks thường ẩn lương, LinkedIn thiên về thị trường quốc tế. Ngoài ra, TopCV có HTML structure dễ parse bằng BeautifulSoup, không cần Selenium hay headless browser.

---

### Q2: "500 records có đủ để xây mô hình ML không?"

> 500 records là đủ cho bài toán regression đơn giản. Theo rule of thumb, cần tối thiểu 10-20 samples cho mỗi feature — chúng em dùng 30 features với 425 model-ready samples, ratio là ~14:1, nằm trong khoảng chấp nhận. Tuy nhiên, nếu có nhiều dữ liệu hơn (5.000-10.000), kết quả sẽ cải thiện đáng kể, đặc biệt cho các mô hình tree-based.

---

### Q3: "R² = 0.561 có tốt không? Tại sao không cao hơn?"

> R² = 0.561 nghĩa là mô hình giải thích 56% biến động lương, còn 44% do các yếu tố chưa capture được. Trong thực tế, lương phụ thuộc vào nhiều yếu tố không có trong dữ liệu: negotiation skill, performance, company size, funding round, cultural fit... Với chỉ thông tin từ tin tuyển dụng, 56% là kết quả **hợp lý**. Các nghiên cứu tương tự trên Indeed/Glassdoor thường đạt R² từ 0.5-0.7.

---

### Q4: "Tại sao Lasso lại tốt hơn Random Forest?"

> Dữ liệu 500 samples với 30 features, nhiều features là binary (one-hot). Lasso hiệu quả vì:
> 1. L1 regularization **tự động loại feature nhiễu** (đẩy hệ số về 0)
> 2. Dataset không quá lớn nên tree-based models chưa có lợi thế
> 3. Random Forest dễ **overfit** trên dataset nhỏ — thể hiện qua CV-R² (0.504) cao hơn test R² (0.419)
>
> Nếu dataset lớn hơn (>5.000), trees thường tốt hơn linear models.

---

### Q5: "Web scraping có hợp pháp không? Ethical concerns?"

> Chúng em tuân thủ các nguyên tắc:
> 1. Chỉ thu thập **dữ liệu công khai** — không login, không bypass security
> 2. **Rate limiting**: nghỉ 1.5 giây giữa mỗi request, không gây DDoS
> 3. **Không thu thập thông tin cá nhân** — chỉ lấy job info (title, salary, company)
> 4. **Mục đích học thuật** — không thương mại
> 5. Theo chuẩn robots.txt, TopCV không cấm scraping trang listing
>
> Tuy nhiên, cần lưu ý Terms of Service khi scale lên production.

---

### Q6: "Feature engineering làm gì? Tại sao cần?"

> Dữ liệu thô chỉ có 12 cột text/number. Feature engineering tạo thêm 30 features mới:
> - **Seniority** (5 levels): Trích xuất từ job title bằng keyword matching — vì title chứa thông tin cấp bậc rất quan trọng
> - **City one-hot** (6 biến): Vì thành phố ảnh hưởng đến mức lương
> - **Tech keywords** (15 biến): Binary flag cho từng công nghệ, cho phép mô hình "biết" vị trí đòi hỏi tech gì
> - **jd_length**: Proxy cho complexity — JD dài thường = vị trí phức tạp = lương cao
> - **exp_missing**: Flag thiếu dữ liệu — bản thân việc thiếu exp cũng chứa thông tin

---

### Q7: "Tại sao phân phối lương không chuẩn? Ảnh hưởng gì?"

> Lương không chuẩn vì:
> 1. Có **right skew**: nhóm nhỏ vị trí CTO/Director lương rất cao (60-80M) kéo tail dài
> 2. Có **lương tối thiểu implicit**: không ai trả dưới mức sống tối thiểu
>
> **Ảnh hưởng**: Không thể dùng parametric tests giả định normal distribution (vd: t-test chuẩn). Phải dùng ANOVA robust hoặc non-parametric alternatives. Với ML models, ảnh hưởng ít hơn vì tree-based không yêu cầu normality.

---

### Q8: "ANOVA F = 48.12 có ý nghĩa gì cụ thể?"

> ANOVA kiểm tra giả thuyết H₀: "Mức lương trung bình giữa các cấp bậc (Intern, Junior, Staff, Senior, Manager) là **bằng nhau**."
>
> F = 48.12 rất lớn, p ≈ 0 → **bác bỏ H₀** với mức ý nghĩa α = 0.05.
>
> Nghĩa là sự khác biệt lương giữa các cấp bậc là **có thật**, không phải do random. Điều này xác nhận seniority là yếu tố quan trọng trong mô hình.

---

### Q9: "Pearson r = 0.639 — giải thích?"

> Pearson r đo mức độ tương quan tuyến tính giữa hai biến, từ -1 đến +1.
> - r = 0.639: tương quan **dương mạnh** — kinh nghiệm tăng thì lương tăng
> - p < 0.000001: **có ý nghĩa thống kê** — không phải ngẫu nhiên
> - Hệ số xác định r² = 0.41 → riêng kinh nghiệm đã giải thích 41% biến động lương
>
> Tuy nhiên, r chỉ đo quan hệ tuyến tính. Thực tế, lương tăng nhanh ở giai đoạn 0-5 năm rồi chậm lại — nên mô hình phi tuyến (RF, GB) cũng cần thiết.

---

### Q10: "Cross-validation là gì? Tại sao CV-R² khác test R²?"

> **Cross-validation 5-fold**: Chia data thành 5 phần, luân phiên dùng 4 phần train và 1 phần test, lặp 5 lần, lấy trung bình. Cho đánh giá tổng quát hơn so với 1 lần train/test split.
>
> CV-R² khác test R² vì:
> - Test R² phụ thuộc vào **1 random split cụ thể** → variance cao
> - CV-R² trung bình trên **5 splits** → ổn định hơn, đáng tin hơn
>
> VD: Random Forest test R² = 0.419 nhưng CV-R² = 0.504 → model ổn nhưng bị xui trên test set cụ thể.

---

### Q11: "Có cách nào cải thiện R² lên 0.7+ không?"

> Có 4 hướng chính:
> 1. **Nhiều data hơn**: 500 → 5.000+ samples giúp tree-based models hoạt động tốt hơn
> 2. **NLP features**: Dùng TF-IDF hoặc word embeddings trên JD text — hiện chỉ dùng jd_length
> 3. **External features**: Thêm company size, industry, funding, Glassdoor rating
> 4. **Non-linear models**: XGBoost, LightGBM, hoặc Neural Networks
>
> Chúng em dự đoán với TF-IDF + XGBoost + 2.000 samples, R² có thể đạt 0.65-0.70.

---

### Q12: "Dự án có thể ứng dụng thực tế không?"

> Có. 3 ứng dụng chính:
> 1. **Người tìm việc**: Nhập vị trí, kinh nghiệm, thành phố → dự đoán khoảng lương hợp lý
> 2. **Nhà tuyển dụng**: Benchmark mức lương so với thị trường để đưa ra offer cạnh tranh
> 3. **Chính sách**: Phân tích supply-demand của từng tech stack theo vùng miền
>
> Bước tiếp theo là xây web app (Streamlit hoặc Flask) để người dùng tương tác trực tiếp.

---

### Q13: "Cái gì khó nhất trong dự án?"

> 3 thách thức lớn nhất:
> 1. **Data quality**: 15% thiếu lương, job title format không đồng nhất (VD: "Senior Dev" vs "Lập Trình Viên Cao Cấp") → phải viết regex phức tạp cho seniority extraction
> 2. **Feature engineering**: Chuyển từ text thô sang features có ý nghĩa — quyết định nào one-hot, nào binary, nào numeric
> 3. **Model selection**: Random Forest có CV-R² cao nhất nhưng test R² thấp → phải hiểu bias-variance tradeoff để chọn Lasso

---

### Q14: "Phân công công việc như thế nào?"

> - **Phạm Hoàng Hải** (Project Lead): Xây dựng web scraper, data pipeline (SQLite), EDA, viết báo cáo
> - **Phạm Tiến Đạt** (Data Analyst): Preprocessing, feature engineering, xây dựng và đánh giá 5 ML models, tạo slides
>
> Cả hai cùng review kết quả và thảo luận insight. Dùng GitHub để quản lý code và version control.

---

### Q15: "Giải thích pipeline từ đầu đến cuối?"

> 1. **Scraper** (`src/main.py`): Gửi request đến TopCV → parse HTML → trích xuất job info → lưu JSON (raw) + SQLite (structured)
> 2. **Preprocessing** (`analysis_pipeline.py`): Load 500 records → clean text → fill missing → tạo 30 features mới → lưu `cleaned_jobs` table
> 3. **Filter**: Lọc 425 records có salary_max → lưu `model_jobs` table
> 4. **EDA**: 10 biểu đồ + 3 statistical tests → lưu `notebooks/figures/`
> 5. **Modeling**: Train/test split 80/20 → StandardScaler → 5 models → so sánh MAE, RMSE, R², CV-R²
> 6. **Output**: Best model (Lasso), feature importance, actual vs predicted plot

---

## TIPS BẢO VỆ

1. **Luôn trả lời bằng số liệu**: "R² = 0.561", "F = 48.12", không nói chung chung
2. **Thừa nhận hạn chế**: Nếu bị hỏi điểm yếu, thành thật → "500 samples chưa đủ lớn, nhưng đủ cho scope đồ án"
3. **Liên hệ lý thuyết**: Nhắc CRISP-DM, bias-variance tradeoff, L1/L2 regularization
4. **Nếu không biết**: "Em chưa khảo sát phần này, nhưng đây là hướng phát triển thú vị"
5. **Giữ bình tĩnh**: Mỗi câu trả lời 30-60 giây, không lan man
