package com.aziz.tomatoleaf

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.media.ExifInterface
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.FileProvider
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

private const val SIZE = 160 // harus sama dengan IMG saat training
private const val GALERI = 1
private const val KAMERA = 2
private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

class MainActivity : Activity() {
    private val env = OrtEnvironment.getEnvironment()
    private lateinit var session: ai.onnxruntime.OrtSession
    private lateinit var labels: List<String>
    private lateinit var image: ImageView
    private lateinit var result: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        session = env.createSession(assets.open("ghostnet_tomato.onnx").readBytes())
        labels = assets.open("labels.txt").bufferedReader().readLines().filter { it.isNotBlank() }

        image = ImageView(this).apply { layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f) }
        result = TextView(this).apply { textSize = 18f; setPadding(32, 32, 32, 32); text = "Ambil foto atau pilih dari galeri" }
        val galeri = Button(this).apply {
            text = "Galeri"
            layoutParams = LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f)
            setOnClickListener { startActivityForResult(Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), GALERI) }
        }
        val kamera = Button(this).apply {
            text = "Kamera"
            layoutParams = LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f)
            setOnClickListener {
                val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
                    .putExtra(MediaStore.EXTRA_OUTPUT, photoUri())
                    .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
                try { startActivityForResult(intent, KAMERA) }
                catch (e: ActivityNotFoundException) { result.text = "Aplikasi kamera tidak ditemukan" }
            }
        }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(image); addView(result)
            addView(LinearLayout(context).apply { addView(galeri); addView(kamera) })
        })
    }

    // file foto kamera selalu sama; dihitung ulang supaya aman kalau activity dibuat ulang
    private fun photoUri(): Uri =
        FileProvider.getUriForFile(this, "$packageName.fileprovider", File(cacheDir, "foto.jpg"))

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        if (resultCode != RESULT_OK) return
        val uri = if (requestCode == KAMERA) photoUri() else data?.data ?: return
        val bmp = decode(uri) ?: run { result.text = "Gagal membaca gambar"; return }
        val (text, box, top) = classify(bmp)
        image.setImageBitmap(drawBox(bmp, box, top))
        result.text = text
    }

    private fun decode(uri: Uri): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outWidth / (sample * 2) >= 640 && bounds.outHeight / (sample * 2) >= 640) sample *= 2
        val raw = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: return null
        val deg = contentResolver.openInputStream(uri)?.use {
            when (ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f
        if (deg == 0f) return raw
        return Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(deg) }, true)
    }

    // kembalian: teks top-3, kotak xyxy (0..1), label teratas
    private fun classify(bmp: Bitmap): Triple<String, FloatArray, String> {
        val px = IntArray(SIZE * SIZE)
        Bitmap.createScaledBitmap(bmp, SIZE, SIZE, true).getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val buf = FloatArray(3 * SIZE * SIZE) // NCHW, RGB
        for (i in px.indices) for (c in 0..2) {
            val v = (px[i] shr (16 - 8 * c)) and 0xFF
            buf[c * SIZE * SIZE + i] = (v / 255f - MEAN[c]) / STD[c]
        }
        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { input ->
            session.run(mapOf("input" to input)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logits = (out[0].value as Array<FloatArray>)[0]
                @Suppress("UNCHECKED_CAST")
                val box = (out[1].value as Array<FloatArray>)[0]
                val e = logits.map { exp((it - logits.max()).toDouble()) }
                val top = e.indices.sortedByDescending { e[it] }.take(3)
                val text = top.joinToString("\n") { "%s: %.1f%%".format(labels[it], 100 * e[it] / e.sum()) }
                return Triple(text, box, "%s %.0f%%".format(labels[top[0]], 100 * e[top[0]] / e.sum()))
            }
        }
    }

    private fun drawBox(src: Bitmap, b: FloatArray, label: String): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val w = out.width.toFloat(); val h = out.height.toFloat(); val s = maxOf(w, h) / 100f
        val l = b[0].coerceIn(0f, 1f) * w; val t = b[1].coerceIn(0f, 1f) * h
        val r = b[2].coerceIn(0f, 1f) * w; val bt = b[3].coerceIn(0f, 1f) * h
        val p = Paint().apply { color = Color.RED; style = Paint.Style.STROKE; strokeWidth = s; isAntiAlias = true }
        val c = Canvas(out)
        c.drawRect(l, t, r, bt, p)
        p.style = Paint.Style.FILL; p.color = Color.YELLOW; p.textSize = s * 4.5f; p.setShadowLayer(s, 0f, 0f, Color.BLACK)
        c.drawText(label, l + s * 1.5f, t + s * 5.5f, p)
        return out
    }
}
