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

            <p><strong>Motif:</strong> {{ ucfirst(session('data')['predicted_class']) }}</p>
            <p><strong>Akurasi (Confidence):</strong> {{ number_format(session('data')['confidence'] * 100, 2) }}%</p>

            <!-- Menampilkan Persentase Semua Kelas -->
            @if(isset(session('data')['probabilities']))
                <div style="margin-top: 15px;">
                    <h4>Persentase Setiap Kelas:</h4>
                    <ul style="list-style: none; padding: 0; max-width: 400px;">
                        @foreach(session('data')['probabilities'] as $class => $prob)
                            @php
                                $percent = round($prob * 100, 2);
                            @endphp
                            <li style="margin-bottom: 10px;">
                                <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                                    <span><strong>{{ ucfirst($class) }}</strong></span>
                                    <span>{{ number_format($percent, 2) }}%</span>
                                </div>
                                <div style="background: #ddd; border-radius: 4px; height: 10px; overflow: hidden;">
                                    <div style="background: {{ $class === session('data')['predicted_class'] ? '#4caf50' : '#2196f3' }}; width: {{ $percent }}%; height: 100%;"></div>
                                </div>
                            </li>
                        @endforeach
                    </ul>
                </div>
            @endif
        </div>
    @endif

    @if(session('error'))
        <div style="margin-top: 20px; padding: 15px; background: #fee; color: #c00; border-radius: 5px;">
            {{ session('error') }}
        </div>
    @endif
</body>
</html>
