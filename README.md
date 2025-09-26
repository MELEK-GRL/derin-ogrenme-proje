###

Bu repo, Akbank Derin Öğrenme Bootcamp kapsamında hazırladığım proje ödevini içermektedir. Projede verilen yönergeler doğrultusunda bir görüntü sınıflandırma problemi ele aldım, CNN tabanlı bir model kurarak eğittim ve sonuçları değerlendirdim.

## Giriş
Çalışmada Cats vs. Dogs veri seti kullanıldı. Görselleri train/validation/test olarak ayırdım ve "ImageDataGenerator" ile veri arttırma (rotation, flip, zoom gibi) yöntemleri uyguladım.  
Modeli oluştururken Conv2D, MaxPooling, Dropout ve Dense katmanlarından oluşan bir CNN mimarisi tercih ettim. Ayrıca transfer learning yöntemlerini de denedim.

Notebook içerisinde sırasıyla:
-Veri yükleme ve ön işleme
- Örnek görseller ve görselleştirmeler
- Model mimarisi
- Eğitim süreci
- Değerlendirme metrikleri
- Grad-CAM görselleri  

yer almaktadır.

## Sonuçlar
Eğitim sonunda elde ettiğim bazı çıktılar:
- Eğitim ve doğrulama için doğruluk/loss grafikleri
- Confusion Matrix ve Classification Report (precision, recall, f1-score)
- Grad-CAM görselleri (modelin hangi bölgelere odaklandığını görmek için)

Farklı batch size, öğrenme oranı, dropout ve optimizer seçenekleriyle yaptığım denemelerde doğruluk oranı değişti. En iyi modelimde doğruluk %XX seviyelerine ulaştı.

## Ekler
Ek olarak bir Streamlit arayüzü oluşturdum. Burada eğittiğim modeli yükleyip görseller üzerinden kolayca tahmin yapılabiliyor. Basit ve anlaşılır bir demo arayüzü olması için tasarladım.

## Sonuç ve Gelecek Çalışmalar
Bu proje ile derin öğrenme kullanarak bir görüntü sınıflandırma problemi çözdüm. Bundan sonrası için:
- Daha büyük veri setleriyle eğitim yapılabilir
- GPU ortamında daha uzun süreli eğitimler denenebilir
- Farklı CNN veya transformer tabanlı modeller araştırılabilir
- Mobil veya web tabanlı uygulama entegrasyonu yapılabilir  

## Kaggle Notebook
Projenin Kaggle notebook link:

🔗 https://www.kaggle.com/code/melekgrl/akbank-bootcamp-cnn-project
