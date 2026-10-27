<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <title>Klasifikasi Motif Endek</title>
</head>
<body style="font-family: sans-serif; padding: 30px;">
    <h2>Upload Gambar Motif Kain Endek</h2>

    <!-- Form Upload -->
    <form action="{{ route('predict.submit') }}" method="POST" enctype="multipart/form-data">
        @csrf
        <input type="file" name="image" required>
        <button type="submit">Analisis Motif</button>
    </form>

    <!-- Menampilkan Hasil Prediksi dari FastAPI via Laravel -->
    @if(session('data'))
        <div style="margin-top: 20px; padding: 15px; background: #eef; border-radius: 5px;">
            <h3>Hasil Prediksi:</h3>
            
            <!-- Menampilkan Gambar yang Di-input -->
            @if(session('image_path'))
                <div style="margin-bottom: 10px;">
                    <p><strong>Gambar yang diunggah:</strong></p>
                    <img src="{{ session('image_path') }}" alt="Preview Gambar" style="max-width: 250px; border-radius: 5px; border: 1px solid #ccc;">
                </div>
            @endif

            <p><strong>Motif:</strong> {{ session('data')['predicted_class'] }}</p>
            <p><strong>Akurasi (Confidence):</strong> {{ session('data')['confidence'] * 100 }}%</p>
        </div>
    @endif
</body>
</html>