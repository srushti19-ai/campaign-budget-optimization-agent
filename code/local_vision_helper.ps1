<#
.SYNOPSIS
Local zero-cost image, OCR, spatial-layout, and MP4 video frame/scene analyzer
using built-in Windows .NET System.Drawing, Windows.Media.Ocr, and Media Foundation.
Accepts a JSON file list via -InputJson (array of full file paths) and writes JSONL/JSON results.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$InputJson
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]

$cs = @'
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

public class LocalVisionCore {
    [ComImport, Guid("70ae66f2-c809-4e4f-8915-bdcb406b7993"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IMFSourceReader {
        void GetStreamSelection(int idx, out bool sel);
        void SetStreamSelection(int idx, bool sel);
        void GetNativeMediaType(int idx, int mtIdx, out IntPtr mt);
        void GetCurrentMediaType(int idx, out IntPtr mt);
        void SetCurrentMediaType(int idx, IntPtr reserved, IntPtr mt);
        void SetCurrentPosition(ref Guid timeFormat, ref PropVariant varPosition);
        void ReadSample(int idx, int controlFlags, out int actualIdx, out int streamFlags, out long timestamp, out IntPtr sample);
        void Flush(int idx);
        void GetServiceForStream(int idx, ref Guid service, ref Guid riid, out IntPtr ppv);
        void GetPresentationAttribute(int idx, ref Guid attr, out PropVariant varAttr);
    }

    [ComImport, Guid("2cd2d921-c447-44a7-a13c-4adabfc247e3"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IMFAttributes {
        void GetItem(ref Guid key, IntPtr val);
        void GetItemType(ref Guid key, out int type);
        void CompareItem(ref Guid key, IntPtr val, out bool res);
        void Compare(IntPtr theirs, int matchType, out bool res);
        void GetUINT32(ref Guid key, out uint val);
        void GetUINT64(ref Guid key, out ulong val);
        void GetDouble(ref Guid key, out double val);
        void GetGUID(ref Guid key, out Guid val);
        void GetStringLength(ref Guid key, out uint len);
        void GetString(ref Guid key, IntPtr str, uint bufSize, out uint len);
        void GetAllocatedString(ref Guid key, out IntPtr str, out uint len);
        void GetBlobSize(ref Guid key, out uint size);
        void GetBlob(ref Guid key, IntPtr buf, uint bufSize, out uint size);
        void GetAllocatedBlob(ref Guid key, out IntPtr buf, out uint size);
        void GetUnknown(ref Guid key, ref Guid riid, out IntPtr ppv);
        void SetItem(ref Guid key, IntPtr val);
        void DeleteItem(ref Guid key);
        void DeleteAllItems();
        void SetUINT32(ref Guid key, uint val);
        void SetUINT64(ref Guid key, ulong val);
        void SetDouble(ref Guid key, double val);
        void SetGUID(ref Guid key, ref Guid val);
    }

    [ComImport, Guid("c40a00f2-b93a-4d80-ae8c-5a1c634f58e4"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IMFSample {
        void Dummy0(); void Dummy1(); void Dummy2(); void Dummy3(); void Dummy4(); void Dummy5();
        void Dummy6(); void Dummy7(); void Dummy8(); void Dummy9(); void Dummy10(); void Dummy11();
        void Dummy12(); void Dummy13(); void Dummy14(); void Dummy15(); void Dummy16(); void Dummy17();
        void Dummy18(); void Dummy19(); void Dummy20(); void Dummy21(); void Dummy22(); void Dummy23();
        void Dummy24(); void Dummy25(); void Dummy26(); void Dummy27(); void Dummy28(); void Dummy29();
        void GetSampleFlags(out uint flags);
        void SetSampleFlags(uint flags);
        void GetSampleTime(out long hns);
        void SetSampleTime(long hns);
        void GetSampleDuration(out long hns);
        void SetSampleDuration(long hns);
        void GetBufferCount(out uint count);
        void GetBufferByIndex(uint idx, out IntPtr buf);
        void ConvertToContiguousBuffer(out IntPtr buf);
    }

    [ComImport, Guid("045fa593-8799-42b8-bc8d-8968c6453507"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IMFMediaBuffer {
        void Lock(out IntPtr ppbBuffer, out uint pcbMaxLength, out uint pcbCurrentLength);
        void Unlock();
        void GetCurrentLength(out uint pcbCurrentLength);
        void SetCurrentLength(uint cbCurrentLength);
        void GetMaxLength(out uint pcbMaxLength);
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PropVariant {
        public ushort vt;
        public ushort r1, r2, r3;
        public long hVal;
        public long dummy;
    }

    [DllImport("mfplat.dll")] public static extern int MFStartup(uint version, uint flags);
    [DllImport("mfplat.dll")] public static extern int MFShutdown();
    [DllImport("mfplat.dll")] public static extern int MFCreateMediaType(out IntPtr ppMFType);
    [DllImport("mfplat.dll")] public static extern int MFCreateAttributes(out IntPtr ppMFAttributes, uint cInitialSize);
    [DllImport("mfreadwrite.dll", CharSet = CharSet.Unicode)]
    public static extern int MFCreateSourceReaderFromURL(string pwszURL, IntPtr pAttributes, out IntPtr ppSourceReader);

    static readonly Guid MF_MT_MAJOR_TYPE = new Guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f");
    static readonly Guid MF_MT_SUBTYPE = new Guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5");
    static readonly Guid MFMediaType_Video = new Guid("73646976-0000-0010-8000-00AA00389B71");
    static readonly Guid MFVideoFormat_RGB32 = new Guid("00000016-0000-0010-8000-00AA00389B71");
    static readonly Guid MF_MT_FRAME_SIZE = new Guid("1652c33d-d6b2-4012-b834-72030849a37d");
    static readonly Guid MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING = new Guid("fb394f3d-ccf1-42ee-bbb3-f9b845d5681d");
    const int MF_SOURCE_READER_FIRST_VIDEO_STREAM = unchecked((int)0xFFFFFFFC);

    public class ImageStats {
        public int Width;
        public int Height;
        public double BrightnessMean;
        public double ContrastStd;
        public double EdgeDensity;
        public double SaturationMean;
        public string DominantTone;
        public byte[] FullPngForOcr;
        public byte[] Top75PngForOcr;
        public byte[] Bottom25PngForOcr;
    }

    public class VideoFrameInfo {
        public double TimestampSec;
        public double BrightnessMean;
        public double SceneDelta;
        public bool IsSceneChange;
        public byte[] PngForOcr;
    }

    public class VideoStats {
        public int Width;
        public int Height;
        public int SampledFrameCount;
        public List<VideoFrameInfo> Frames = new List<VideoFrameInfo>();
    }

    private static Bitmap ScaleForOcr(Bitmap src) {
        int scale = (Math.Min(src.Width, src.Height) < 800) ? 2 : 1;
        int w = src.Width * scale;
        int h = src.Height * scale;
        var dst = new Bitmap(w, h, PixelFormat.Format32bppRgb);
        using (var g = Graphics.FromImage(dst)) {
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
            g.DrawImage(src, 0, 0, w, h);
        }
        return dst;
    }

    private static byte[] ToPngBytes(Bitmap bmp) {
        using (var scaled = ScaleForOcr(bmp))
        using (var ms = new MemoryStream()) {
            scaled.Save(ms, ImageFormat.Png);
            return ms.ToArray();
        }
    }

    private static void ComputePixelMetrics(Bitmap bmp, out double meanLuma, out double stdLuma, out double edgeDensity, out double satMean, out string domTone) {
        int sw = Math.Min(96, Math.Max(8, bmp.Width));
        int sh = Math.Min(96, Math.Max(8, bmp.Height));
        using (var thumb = new Bitmap(sw, sh, PixelFormat.Format24bppRgb)) {
            using (var g = Graphics.FromImage(thumb)) {
                g.InterpolationMode = InterpolationMode.Bilinear;
                g.DrawImage(bmp, 0, 0, sw, sh);
            }
            var rect = new Rectangle(0, 0, sw, sh);
            var bd = thumb.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
            double sumL = 0, sumL2 = 0, sumSat = 0, sumR = 0, sumG = 0, sumB = 0;
            double[,] luma = new double[sw, sh];
            int n = sw * sh;
            try {
                byte[] buf = new byte[Math.Abs(bd.Stride) * sh];
                Marshal.Copy(bd.Scan0, buf, 0, buf.Length);
                int stride = bd.Stride;
                for (int y = 0; y < sh; y++) {
                    int rowOff = y * stride;
                    for (int x = 0; x < sw; x++) {
                        int off = rowOff + x * 3;
                        byte b = buf[off], gr = buf[off + 1], r = buf[off + 2];
                        double l = 0.299 * r + 0.587 * gr + 0.114 * b;
                        luma[x, y] = l;
                        sumL += l;
                        sumL2 += l * l;
                        int mx = Math.Max(r, Math.Max(gr, b));
                        int mn = Math.Min(r, Math.Min(gr, b));
                        double sat = (mx == 0) ? 0.0 : (double)(mx - mn) / mx;
                        sumSat += sat;
                        sumR += r; sumG += gr; sumB += b;
                    }
                }
            } finally {
                thumb.UnlockBits(bd);
            }
            meanLuma = Math.Round(sumL / n, 2);
            double var = Math.Max(0.0, (sumL2 / n) - (meanLuma * meanLuma));
            stdLuma = Math.Round(Math.Sqrt(var), 2);
            satMean = Math.Round(sumSat / n, 3);

            int edges = 0;
            for (int y = 0; y < sh - 1; y++) {
                for (int x = 0; x < sw - 1; x++) {
                    double gx = Math.Abs(luma[x + 1, y] - luma[x, y]);
                    double gy = Math.Abs(luma[x, y + 1] - luma[x, y]);
                    if (gx + gy > 32.0) edges++;
                }
            }
            edgeDensity = Math.Round((double)edges / ((sw - 1) * (sh - 1)), 3);

            double avgR = sumR / n, avgG = sumG / n, avgB = sumB / n;
            if (satMean < 0.15) {
                domTone = meanLuma > 175 ? "bright_neutral" : (meanLuma < 85 ? "dark_neutral" : "balanced_neutral");
            } else if (avgR >= avgG && avgR >= avgB) {
                domTone = "warm_red_amber";
            } else if (avgG >= avgR && avgG >= avgB) {
                domTone = "green_natural";
            } else {
                domTone = "cool_blue";
            }
        }
    }

    public static ImageStats AnalyzeImage(string path) {
        using (var fs = File.OpenRead(path))
        using (var img = Image.FromStream(fs, false, true))
        using (var bmp = new Bitmap(img)) {
            var st = new ImageStats { Width = bmp.Width, Height = bmp.Height };
            ComputePixelMetrics(bmp, out st.BrightnessMean, out st.ContrastStd, out st.EdgeDensity, out st.SaturationMean, out st.DominantTone);
            st.FullPngForOcr = ToPngBytes(bmp);

            int topH = Math.Max(1, (int)Math.Round(bmp.Height * 0.75));
            int botH = Math.Max(1, bmp.Height - topH);
            using (var topBmp = bmp.Clone(new Rectangle(0, 0, bmp.Width, topH), PixelFormat.Format32bppRgb)) {
                st.Top75PngForOcr = ToPngBytes(topBmp);
            }
            using (var botBmp = bmp.Clone(new Rectangle(0, topH, bmp.Width, botH), PixelFormat.Format32bppRgb)) {
                st.Bottom25PngForOcr = ToPngBytes(botBmp);
            }
            return st;
        }
    }

    private static double[] DownsampleLuma32(Bitmap bmp) {
        double[] vec = new double[32 * 32];
        using (var thumb = new Bitmap(32, 32, PixelFormat.Format24bppRgb)) {
            using (var g = Graphics.FromImage(thumb)) {
                g.InterpolationMode = InterpolationMode.Bilinear;
                g.DrawImage(bmp, 0, 0, 32, 32);
            }
            var bd = thumb.LockBits(new Rectangle(0, 0, 32, 32), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
            try {
                byte[] buf = new byte[Math.Abs(bd.Stride) * 32];
                Marshal.Copy(bd.Scan0, buf, 0, buf.Length);
                int k = 0;
                for (int y = 0; y < 32; y++) {
                    int rowOff = y * bd.Stride;
                    for (int x = 0; x < 32; x++) {
                        int off = rowOff + x * 3;
                        vec[k++] = 0.299 * buf[off + 2] + 0.587 * buf[off + 1] + 0.114 * buf[off];
                    }
                }
            } finally {
                thumb.UnlockBits(bd);
            }
        }
        return vec;
    }

    public static VideoStats AnalyzeVideo(string path, double sampleIntervalSec) {
        var vs = new VideoStats();
        int hr = MFStartup(0x00020070, 0);
        if (hr != 0) throw new InvalidOperationException("MFStartup failed: " + hr);

        IntPtr attrPtr = IntPtr.Zero, readerPtr = IntPtr.Zero, mtPtr = IntPtr.Zero, curMtPtr = IntPtr.Zero;
        try {
            hr = MFCreateAttributes(out attrPtr, 1);
            if (hr != 0) throw new InvalidOperationException("MFCreateAttributes failed: " + hr);
            var attr = (IMFAttributes)Marshal.GetObjectForIUnknown(attrPtr);
            Guid gEnable = MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING;
            attr.SetUINT32(ref gEnable, 1);

            hr = MFCreateSourceReaderFromURL(path, attrPtr, out readerPtr);
            if (hr != 0) throw new InvalidOperationException("MFCreateSourceReaderFromURL failed: " + hr);
            var reader = (IMFSourceReader)Marshal.GetObjectForIUnknown(readerPtr);

            MFCreateMediaType(out mtPtr);
            var mt = (IMFAttributes)Marshal.GetObjectForIUnknown(mtPtr);
            Guid gMaj = MF_MT_MAJOR_TYPE, gVid = MFMediaType_Video;
            Guid gSub = MF_MT_SUBTYPE, gRgb = MFVideoFormat_RGB32;
            mt.SetGUID(ref gMaj, ref gVid);
            mt.SetGUID(ref gSub, ref gRgb);
            reader.SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, IntPtr.Zero, mtPtr);

            reader.GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, out curMtPtr);
            var curMt = (IMFAttributes)Marshal.GetObjectForIUnknown(curMtPtr);
            Guid gSize = MF_MT_FRAME_SIZE;
            ulong wh;
            curMt.GetUINT64(ref gSize, out wh);
            vs.Width = (int)(wh >> 32);
            vs.Height = (int)(wh & 0xFFFFFFFF);

            long stepHns = (long)(sampleIntervalSec * 10000000.0);
            long nextTargetHns = 0;
            double[] prevLuma = null;
            int rawDecoded = 0;
            int totalCalls = 0;
            int nullStreak = 0;

            while (totalCalls < 6000 && rawDecoded < 4000 && vs.SampledFrameCount < 30) {
                totalCalls++;
                IntPtr samplePtr = IntPtr.Zero;
                int actualIdx = 0, flags = 0;
                long ts = 0;
                reader.ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, out actualIdx, out flags, out ts, out samplePtr);
                if ((flags & 2) != 0 || (flags & 1) != 0) {
                    if (samplePtr != IntPtr.Zero) Marshal.Release(samplePtr);
                    break;
                }
                if (samplePtr == IntPtr.Zero) {
                    nullStreak++;
                    if (nullStreak >= 20) break;
                    continue;
                }
                nullStreak = 0;
                rawDecoded++;

                try {
                    if (ts >= nextTargetHns) {
                        var sample = (IMFSample)Marshal.GetObjectForIUnknown(samplePtr);
                        IntPtr bufPtr;
                        sample.ConvertToContiguousBuffer(out bufPtr);
                        try {
                            var buf = (IMFMediaBuffer)Marshal.GetObjectForIUnknown(bufPtr);
                            IntPtr pData; uint maxLen, curLen;
                            buf.Lock(out pData, out maxLen, out curLen);
                            try {
                                using (var bmp = new Bitmap(vs.Width, vs.Height, vs.Width * 4, PixelFormat.Format32bppRgb, pData)) {
                                    double[] curLuma = DownsampleLuma32(bmp);
                                    double meanB = 0;
                                    for (int i = 0; i < curLuma.Length; i++) meanB += curLuma[i];
                                    meanB = Math.Round(meanB / curLuma.Length, 2);

                                    double delta = 0.0;
                                    bool isChange = (prevLuma == null);
                                    if (prevLuma != null) {
                                        double sumDiff = 0.0;
                                        for (int i = 0; i < curLuma.Length; i++) sumDiff += Math.Abs(curLuma[i] - prevLuma[i]);
                                        delta = Math.Round(sumDiff / curLuma.Length, 2);
                                        isChange = delta >= 18.0;
                                    }
                                    prevLuma = curLuma;

                                    vs.Frames.Add(new VideoFrameInfo {
                                        TimestampSec = Math.Round(ts / 10000000.0, 2),
                                        BrightnessMean = meanB,
                                        SceneDelta = delta,
                                        IsSceneChange = isChange,
                                        PngForOcr = ToPngBytes(bmp)
                                    });
                                    vs.SampledFrameCount++;
                                    nextTargetHns = ts + stepHns;
                                }
                            } finally { buf.Unlock(); }
                        } finally { Marshal.Release(bufPtr); }
                    }
                } finally {
                    Marshal.Release(samplePtr);
                }
            }
        } finally {
            if (curMtPtr != IntPtr.Zero) Marshal.Release(curMtPtr);
            if (mtPtr != IntPtr.Zero) Marshal.Release(mtPtr);
            if (readerPtr != IntPtr.Zero) Marshal.Release(readerPtr);
            if (attrPtr != IntPtr.Zero) Marshal.Release(attrPtr);
            MFShutdown();
        }
        return vs;
    }
}
'@

Add-Type -TypeDefinition $cs -ReferencedAssemblies System.Drawing

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    return $netTask.GetAwaiter().GetResult()
}

$ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new("en-GB"))
if (-not $ocrEngine) {
    $ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}

function Invoke-OcrOnPngBytes([byte[]]$pngBytes) {
    if (-not $ocrEngine -or -not $pngBytes -or $pngBytes.Length -eq 0) {
        return @{ text = ""; status = "unavailable"; error = "OCR engine unavailable" }
    }
    try {
        $ms = [System.IO.MemoryStream]::new($pngBytes)
        try {
            $ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
            try {
                $dec = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
                $sb = Await-WinRT ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
                $ocr = Await-WinRT ($ocrEngine.RecognizeAsync($sb)) ([Windows.Media.Ocr.OcrResult])
                $txt = ($ocr.Text -replace '\s+', ' ').Trim()
                return @{ text = $txt; status = $(if ($txt) { "ok" } else { "empty" }); error = $null }
            } finally { $ras.Dispose() }
        } finally { $ms.Dispose() }
    } catch {
        return @{ text = ""; status = "error"; error = $_.Exception.Message }
    }
}

$paths = Get-Content -Path $InputJson -Raw -Encoding UTF8 | ConvertFrom-Json
if ($paths -is [string]) { $paths = @($paths) }

$results = @()
foreach ($p in $paths) {
    $ext = [System.IO.Path]::GetExtension($p).ToLowerInvariant()
    try {
        if ($ext -in @('.jpg', '.jpeg', '.png', '.webp')) {
            $imgStats = [LocalVisionCore]::AnalyzeImage($p)
            $fullOcr = Invoke-OcrOnPngBytes $imgStats.FullPngForOcr
            $topOcr = Invoke-OcrOnPngBytes $imgStats.Top75PngForOcr
            $botOcr = Invoke-OcrOnPngBytes $imgStats.Bottom25PngForOcr
            $results += [ordered]@{
                path = $p
                status = "ok"
                media_type = "image"
                width = $imgStats.Width
                height = $imgStats.Height
                brightness_mean = $imgStats.BrightnessMean
                contrast_std = $imgStats.ContrastStd
                edge_density = $imgStats.EdgeDensity
                saturation_mean = $imgStats.SaturationMean
                dominant_tone = $imgStats.DominantTone
                ocr_text = $fullOcr.text
                ocr_status = $fullOcr.status
                ocr_error = $fullOcr.error
                spatial_regions = [ordered]@{
                    top_75_pct_ocr = $topOcr.text
                    bottom_25_pct_ocr = $botOcr.text
                }
                video_scenes = @()
                error = $null
            }
        } elseif ($ext -in @('.mp4', '.mov', '.webm')) {
            $vStats = [LocalVisionCore]::AnalyzeVideo($p, 1.5)
            $scenes = @()
            $allOcr = New-Object System.Collections.Generic.List[string]
            for ($i = 0; $i -lt $vStats.Frames.Count; $i++) {
                $fr = $vStats.Frames[$i]
                $runOcr = ($i -eq 0) -or ($i -eq $vStats.Frames.Count - 1) -or $fr.IsSceneChange
                $ocrRes = if ($runOcr) { Invoke-OcrOnPngBytes $fr.PngForOcr } else { @{ text = ""; status = "skipped" } }
                if ($ocrRes.text -and -not $allOcr.Contains($ocrRes.text)) {
                    $allOcr.Add($ocrRes.text)
                }
                $scenes += [ordered]@{
                    timestamp_sec = $fr.TimestampSec
                    brightness_mean = $fr.BrightnessMean
                    scene_delta = $fr.SceneDelta
                    is_scene_change = $fr.IsSceneChange
                    ocr_text = $ocrRes.text
                }
            }
            $joinedOcr = ($allOcr -join " | ").Trim()
            $avgB = if ($scenes.Count -gt 0) {
                $sumB = 0.0
                foreach ($sc in $scenes) { $sumB += [double]$sc.brightness_mean }
                [math]::Round($sumB / $scenes.Count, 2)
            } else { $null }
            $results += [ordered]@{
                path = $p
                status = $(if ($vStats.SampledFrameCount -gt 0) { "ok" } else { "invalid" })
                media_type = "video"
                width = $vStats.Width
                height = $vStats.Height
                brightness_mean = $avgB
                contrast_std = $null
                edge_density = $null
                saturation_mean = $null
                dominant_tone = $null
                ocr_text = $joinedOcr
                ocr_status = $(if ($joinedOcr) { "ok" } else { "empty" })
                ocr_error = $null
                spatial_regions = @{}
                video_scenes = $scenes
                error = $(if ($vStats.SampledFrameCount -gt 0) { $null } else { "No video frames decoded." })
            }
        } else {
            $results += [ordered]@{ path = $p; status = "invalid"; media_type = "unknown"; error = "Unsupported extension: $ext" }
        }
    } catch {
        $results += [ordered]@{ path = $p; status = "invalid"; media_type = $(if ($ext -in @('.mp4','.mov','.webm')) { "video" } else { "image" }); error = $_.Exception.Message }
    }
}

$results | ConvertTo-Json -Depth 6 -Compress
