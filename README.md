# E-ticaret Seans Değeri Tahmin Projesi

Bu proje, bir e-ticaret platformundaki kullanıcı seans verilerini kullanarak, her bir seansın sonunda oluşacak olan değeri (`session_value`) tahmin etmeyi amaçlayan bir makine öğrenmesi modelini içermektedir. Proje, Datathon 2025 Kaggle yarışması verileriyle geliştirilmiştir.

## Projenin Amacı

Projenin temel hedefi, bir kullanıcının bir seans (oturum) boyunca gerçekleştirdiği `VIEW`, `ADD_CART`, `BUY` gibi davranışsal olayları analiz ederek, o seansın finansal değerini önceden tahmin eden bir regresyon modeli kurmaktır. Bu tür bir model, pazarlama kampanyalarının etkinliğini ölçmek, yüksek değerli seansları anlık olarak tespit etmek ve kullanıcı davranışlarını daha iyi anlamak için kullanılabilir.

## Uygulanan Metodoloji ve Adımlar

Proje, baştan sona bir veri bilimi iş akışı izlenerek yapılandırılmıştır:

1.  **Veri Analizi ve Özellik Mühendisliği (Feature Engineering):**

    - `event_time` sütunu `datetime` objesine çevrilerek zaman bazlı analizlere olanak tanındı.
    - Her bir olay için `event_hour`, `day_of_week` gibi zaman özellikleri türetildi.
    - Olay bazlı (`event-level`) veri seti, her bir `user_session`'ı tek bir satırda temsil edecek şekilde **özetlendi (aggregation)**. Bu süreçte şu gibi yeni özellikler oluşturuldu:
      - Her seanstaki `VIEW`, `ADD_CART`, `BUY`, `REMOVE_CART` olaylarının toplam sayısı.
      - Her seansın toplam süresi (`session_duration_minutes`).
      - Seansta görüntülenen benzersiz ürün sayısı (`distinct_products_viewed`).
      - Seansın başlangıç saati ve günün hangi bölümünde (`Sabah`, `Öğlen` vb.) başladığı.
    - `session_duration_minutes` özelliğindeki aşırı aykırı değerler (outliers), verinin %98'lik dilimine göre `clip` metodu ile baskılandı.
    - Oluşturulan kategorik özellikler (`session_day_of_week`, `session_day_part`), `pd.get_dummies` ile One-Hot Encoding tekniği kullanılarak sayısallaştırıldı.

2.  **Model Geliştirme ve Seçimi:**
    - Tabular verilerdeki yüksek performansı sebebiyle **LightGBM** modeli temel (baseline) model olarak kuruldu ve **19.06 RMSE** skoru elde edildi.
    - Alternatif olarak, sektördeki en güçlü modellerden biri olan **XGBoost** denendi ve **18.78 RMSE** skoru ile LightGBM'e göre daha iyi bir performans sergilediği gözlemlendi.
    - XGBoost modelinin performansını daha da artırmak amacıyla `RandomizedSearchCV` ile bir **hiperparametre optimizasyonu** denemesi yapıldı. Ancak bu arama sonucunda bulunan parametrelerin, modelin varsayılan (default) ayarlarından daha iyi bir sonuç vermediği tespit edildi. Bu nedenle projeye varsayılan ayarlara sahip XGBoost modeli ile devam edildi.

## Sonuçlar

Yapılan model karşılaştırmaları sonucunda, **XGBoost Regressor** modeli projenin en iyi modeli olarak seçilmiştir. Model, doğrulama seti üzerinde **18.78 RMSE** (Kök Ortalama Kare Hata) değerine ulaşmıştır. Bu sonuç, modelin bir seansın değerini ortalamada yaklaşık 18.78 birimlik bir hata payıyla tahmin edebildiğini göstermektedir. Modelin başarısında, özellikle seans süresi, olay sayıları ve zaman bazlı olarak türetilen özelliklerin önemli rol oynadığı düşünülmektedir.

## Kullanılan Kütüphaneler ve Araçlar

- Python
- Pandas & NumPy
- Scikit-learn (`train_test_split`, `RandomizedSearchCV`, `metrics`)
- **XGBoost & LightGBM**
- VS Code & Jupyter Notebook
- Kaggle API

## Proje Nasıl Çalıştırılır?

1.  **Repo Klonlama:** Bu repoyu `git clone` komutu ile bilgisayarınıza indirin.
2.  **Kütüphanelerin Yüklenmesi:** Gerekli kütüphaneleri `requirements.txt` dosyasını kullanarak yükleyin:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Verinin İndirilmesi:** Kaggle API anahtarınızın (`kaggle.json`) kurulu olduğundan emin olun. Ardından terminal üzerinden aşağıdaki komutla yarışma verilerini `data/` klasörüne indirin:
    ```bash
    kaggle competitions download -c datathon-2025 -p data/ --unzip
    ```
4.  **Modelin Eğitilmesi:** `src` klasöründeki ana script'i çalıştırarak tüm veri hazırlama, model eğitme ve tahmin sürecini başlatın. İşlem tamamlandığında, projenin ana dizininde `submission_final.csv` dosyası oluşturulacaktır.
    ```bash
    python src/train.py
    ```
