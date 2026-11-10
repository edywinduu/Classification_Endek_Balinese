<?php

namespace App\Http\Controllers;

use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;

class PredictionController extends Controller
{
    public function index(){
        return view('predict');
    }

    public function analyze(Request $request){
        // 1. Validasi input gambar dari user
        $request->validate([
            'image' => 'required|image|mimes:jpeg,png,jpg|max:5120',
        ]);

        $image = $request->file('image');

        // 1. Simpan gambar ke folder storage/app/public/uploads
        $path = $image->store('uploads', 'public');

        // 2. Kirim gambar ke FastAPI (seperti sebelumnya)
        $response = Http::attach(
            'file', 
            file_get_contents($image->path()), 
            $image->getClientOriginalName()
        )->post('http://127.0.0.1:8001/predict');

        if ($response->successful()) {
            $result = $response->json();

            if (isset($result['probabilities']) && is_array($result['probabilities'])) {
                arsort($result['probabilities']);
            }
            
            // 3. Kembalikan data hasil prediksi BESERTA path gambar yang diunggah
            return back()->with([
                'success' => 'Prediksi berhasil!',
                'data' => $result,
                'image_path' => asset('storage/' . $path) // URL publik gambar
            ]);
        }

        return back()->with('error', 'Gagal terhubung ke AI Engine (FastAPI).');
    }
}