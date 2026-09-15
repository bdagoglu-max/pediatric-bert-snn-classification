# GitHub paketinin kapsamı

Bu paket, makaledeki **dense BERT ve hibrit BERT-SNN modellerinin** uygulanmasını ve bu modellere ait yeniden üretilebilirlik materyallerini paylaşmak amacıyla hazırlanmıştır.

Paylaşılan içerikler: preprocessing kuralları, stop-word listesi, negation işlemi, ICD-10 grup eşlemesi, neural model ayarları ve seed'leri, sınıflandırma metrikleri, confusion matrix üretimi, latency, spike-rate ve sınıflandırma başlığına ait analitik proxy hesabıdır.

Klinik veri seti paylaşılmamaktadır. Ayrıca bu repository, makaledeki her bir analizin eksiksiz yeniden üretim paketi olarak sunulmamaktadır; tekrarlı geleneksel makine öğrenmesi baseline'ı ve makale düzeyindeki inferans testleri bu açık paketin kapsamı dışındadır.

GitHub'a yüklemeden önce `data/`, `outputs/`, `token_cache/` veya herhangi bir hasta/EHR dosyasının repository'ye eklenmediğini kontrol edin.
