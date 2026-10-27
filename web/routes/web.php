<?php

use Illuminate\Support\Facades\Route;
use App\Http\Controllers\PredictionController;

Route::get('/', function () {
    return view('welcome');
});
Route::get('/predict', [PredictionController::class, 'index']);
Route::post('/predict', [PredictionController::class, 'analyze'])->name('predict.submit');