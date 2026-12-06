using System.Text;
using H3NetRuntime;
using H3NetRuntime.WebUI;
using Microsoft.Extensions.FileProviders;

// The demo/executable messages are Chinese. On a Windows console the default
// OEM code page renders them as mojibake (and redirecting to a log file keeps
// the damage); force UTF-8 so console and piped logs stay readable everywhere.
try { Console.OutputEncoding = new UTF8Encoding(false); }
catch (Exception) { /* redirected streams on some hosts refuse a re-encode */ }

var switchMappings = new Dictionary<string, string>
{
    ["--edition"] = "H3:Edition",
    ["--port"] = "H3:Port",
    ["--host"] = "H3:Host",
    ["--model-dir"] = "H3:ModelDir",
    ["--model-root"] = "H3:ModelRoot",
    ["--config"] = "H3:ConfigPath",
    ["--output"] = "H3:OutputDir",
    ["--preload"] = "H3:PreloadOnStart",
    ["--keep-resident-vae"] = "H3:KeepResidentVae",
    ["--keep-dit"] = "H3:KeepDit"
};

var builder = WebApplication.CreateBuilder(new WebApplicationOptions
{
    Args = args,
    // Resolve appsettings.json and wwwroot next to the binary, so the app can
    // be started from any working directory (shortcut, service, CI step).
    ContentRootPath = AppContext.BaseDirectory,
    WebRootPath = Path.Combine(AppContext.BaseDirectory, "wwwroot")
});
builder.Configuration.AddCommandLine(args, switchMappings);

var options = new WebUiOptions();
builder.Configuration.GetSection("H3").Bind(options);
// Working dirs follow the launch directory; model paths follow appsettings.
options.Normalize(Directory.GetCurrentDirectory(), AppContext.BaseDirectory);

builder.WebHost.UseUrls($"http://{options.Host}:{options.Port}");
builder.WebHost.ConfigureKestrel(kestrel => kestrel.Limits.MaxRequestBodySize = 512L * 1024 * 1024);

builder.Services.AddSingleton(options);
builder.Services.AddSingleton<RuntimeHost>();
builder.Services.AddSingleton<HistoryStore>();
builder.Services.AddSingleton<JobManager>();
builder.Services.ConfigureHttpJsonOptions(json =>
{
    json.SerializerOptions.DefaultIgnoreCondition =
        System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull;
});

WebApplication app = builder.Build();

var startupLogger = app.Services.GetRequiredService<ILoggerFactory>().CreateLogger("startup");
startupLogger.LogInformation("H3 WebUI edition={Edition} port={Port} model={Model}",
    options.Edition, options.Port, options.ModelDir ?? "(auto)");

// Print the resolved component paths before the first request: the engine
// loads whatever these point at, and a wrong pack is otherwise only visible as
// a bad video an hour later.
{
    RuntimeHost probe = app.Services.GetRequiredService<RuntimeHost>();
    foreach (string line in probe.Discovery.Describe()) startupLogger.LogInformation("{Line}", line);
}

var jobs = app.Services.GetRequiredService<JobManager>();
jobs.Start();

bool loopbackOnly = options.Host is "127.0.0.1" or "localhost" or "::1" or "[::1]";
app.Use(async (ctx, next) =>
{
    ctx.Response.Headers["X-Content-Type-Options"] = "nosniff";
    ctx.Response.Headers["Referrer-Policy"] = "no-referrer";
    ctx.Response.Headers["Content-Security-Policy"] =
        "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'";

    if (loopbackOnly)
    {
        string host = ctx.Request.Host.Host;
        if (!string.Equals(host, "127.0.0.1", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(host, "::1", StringComparison.OrdinalIgnoreCase))
        {
            ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
            await ctx.Response.WriteAsJsonAsync(new { error = "禁止非法 Host 头访问。" });
            return;
        }
    }

    if (HttpMethods.IsPost(ctx.Request.Method) ||
        HttpMethods.IsPut(ctx.Request.Method) ||
        HttpMethods.IsDelete(ctx.Request.Method))
    {
        string? origin = ctx.Request.Headers.Origin.FirstOrDefault();
        if (!string.IsNullOrEmpty(origin))
        {
            if (!Uri.TryCreate(origin, UriKind.Absolute, out Uri? originUri) ||
                !string.Equals(originUri.Host, ctx.Request.Host.Host, StringComparison.OrdinalIgnoreCase) ||
                (ctx.Request.Host.Port.HasValue && originUri.Port != ctx.Request.Host.Port.Value))
            {
                ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
                await ctx.Response.WriteAsJsonAsync(new { error = "禁止跨站写操作。" });
                return;
            }
        }
    }

    await next();
});

app.UseDefaultFiles();
app.UseStaticFiles();

// Outputs (MP4 + preview PNG) and uploaded references are served from disk so
// the browser can stream them without an extra round trip through the API.
app.UseStaticFiles(new StaticFileOptions
{
    FileProvider = new PhysicalFileProvider(options.OutputDir),
    RequestPath = "/files/outputs",
    OnPrepareResponse = ctx => ctx.Context.Response.Headers.CacheControl = "no-cache"
});
app.UseStaticFiles(new StaticFileOptions
{
    FileProvider = new PhysicalFileProvider(options.UploadDir),
    RequestPath = "/files/uploads"
});

// ------------------------------------------------------------------- config

app.MapGet("/api/config", (WebUiOptions o, RuntimeHost host) =>
{
    ModelDiscovery discovery = host.Discovery;
    return new ConfigResponse
    {
        Edition = o.Edition,
        AdvancedEnabled = o.Advanced,
        Version = H3Runtime.Version,
        AbiVersion = H3Runtime.AbiVersion,
        ModelLoaded = host.IsLoaded,
        // The engine has not been touched yet at this point, so the error comes
        // from the file probe: the shell can explain a missing pack on first paint.
        ModelError = host.LastError ?? discovery.Error,
        ModelDir = Slash(discovery.PackDir ?? host.ModelDir),
        ModelPackDir = Slash(discovery.PackDir ?? string.Empty),
        OutputDir = Slash(o.OutputDir),
        BuildInfoJson = H3Runtime.BuildInfoJson,
        Presets = Presets.All.ToList(),
        Resolutions = Presets.Resolutions.ToList(),
        FrameChoices = Presets.FrameChoices.ToList(),
        Packs = host.ScanPacks(),
        UploadEnabled = true,
        MaxFrames = 362,
        DefaultPort = o.Port,
        Modes = GenerationModes.All.ToList(),
        Ref2vaAvailable = discovery.Ref2VaPresent,
        ModelComponents = discovery.Components.Select(c => new ModelComponentView
        {
            Key = c.Key,
            Label = c.Label,
            Slot = c.Slot,
            Path = Slash(c.Path ?? string.Empty),
            Required = c.Required,
            Present = c.Present
        }).ToList(),
        ModelSearchPaths = discovery.Searched.Select(Slash).ToList(),
        VaePath = VaePathOf(o)
    };
});

app.MapGet("/api/status", (WebUiOptions o, RuntimeHost host, JobManager queue) =>
{
    bool loaded = host.TryEnsure(out _, out string? error);
    return new StatusResponse
    {
        ModelLoaded = loaded,
        ModelError = error,
        ModelDir = host.ModelDir,
        DeviceInfoJson = host.DeviceInfoJson,
        ModelInfoJson = host.ModelInfoJson,
        CacheInfoJson = host.CacheInfoJson,
        Busy = queue.Active().Any(j => j.Status is "running" or "cancelling"),
        VaePath = VaePathOf(o)
    };
});

app.MapGet("/api/health", () => Results.Ok(new { status = "ok", at = DateTimeOffset.Now }));

// ------------------------------------------------------------------- jobs

app.MapPost("/api/generate", (GenerateApiRequest request, JobManager queue) =>
{
    try
    {
        JobView job = queue.Submit(request);
        return Results.Json(job, statusCode: StatusCodes.Status202Accepted);
    }
    catch (ArgumentException ex)
    {
        return Results.BadRequest(new { error = ex.Message });
    }
    catch (InvalidOperationException ex)
    {
        return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status503ServiceUnavailable);
    }
    catch (H3RuntimeException ex)
    {
        return Results.Json(new { error = ex.Message, status = (int)ex.Status },
            statusCode: StatusCodes.Status503ServiceUnavailable);
    }
});

app.MapGet("/api/jobs", (JobManager queue) => queue.Active());

app.MapGet("/api/jobs/{id}", (string id, JobManager queue) =>
    queue.Get(id) is { } job ? Results.Ok(job) : Results.NotFound(new { error = "任务不存在。" }));

app.MapPost("/api/jobs/{id}/cancel", (string id, JobManager queue) =>
    queue.Cancel(id) ? Results.Ok(new { cancelled = true }) : Results.NotFound(new { error = "任务不存在或已结束。" }));

app.MapGet("/api/history", (JobManager queue) => queue.History());

// ----------------------------------------------------------------- engine ops

app.MapPost("/api/preload", (PreloadApiRequest? body, JobManager queue) =>
{
    try
    {
        JobManager.PreloadOutcome outcome = queue.Preload(body ?? new PreloadApiRequest());
        return Results.Ok(new PreloadResponse
        {
            ElapsedMs = Math.Round(outcome.ElapsedMs),
            ModelDir = outcome.ModelDir
        });
    }
    catch (InvalidOperationException ex)
    {
        return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status409Conflict);
    }
    catch (H3RuntimeException ex)
    {
        return Results.Json(new { error = ex.Message, status = (int)ex.Status },
            statusCode: StatusCodes.Status500InternalServerError);
    }
});

app.MapPost("/api/model/select", (ModelSelectRequest body, WebUiOptions o, JobManager queue) =>
{
    if (!o.Advanced)
        return Results.Json(new { error = "通用版不支持切换模型包。" }, statusCode: StatusCodes.Status403Forbidden);
    if (string.IsNullOrWhiteSpace(body.ModelDir))
        return Results.BadRequest(new { error = "modelDir 不能为空。" });
    try
    {
        string modelDir = queue.SelectModel(body.ModelDir, body.ConfigPath);
        return Results.Ok(new { modelDir });
    }
    catch (InvalidOperationException ex)
    {
        return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status409Conflict);
    }
    catch (Exception ex)
    {
        return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status400BadRequest);
    }
});

app.MapPost("/api/cache/clear", (JobManager queue) =>
{
    try
    {
        string info = queue.ClearCache();
        return Results.Ok(new { cleared = true, info });
    }
    catch (InvalidOperationException ex)
    {
        return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status409Conflict);
    }
    catch (Exception ex)
    {
        return Results.Json(new { error = ex.Message }, statusCode: StatusCodes.Status500InternalServerError);
    }
});

/// Re-probes the disk after the user drops weights in place; does not touch a
/// loaded engine, so it is safe to call at any time.
app.MapPost("/api/model/refresh", (RuntimeHost host) =>
{
    host.Refresh();
    ModelDiscovery discovery = host.Discovery;
    return Results.Ok(new
    {
        usable = discovery.IsUsable,
        packDir = Slash(discovery.PackDir ?? string.Empty),
        ref2va = discovery.Ref2VaPresent,
        error = discovery.Error,
        missing = discovery.Missing.Select(c => c.Label).ToList()
    });
});

// ------------------------------------------------------------------- upload

string[] allowedExtensions =
{
    ".png", ".jpg", ".jpeg", ".webp", ".bmp",
    ".mp4", ".mov", ".webm", ".mkv",
    ".wav", ".mp3", ".flac", ".m4a", ".ogg"
};

app.MapPost("/api/upload", async (HttpRequest request, WebUiOptions o) =>
{
    if (!request.HasFormContentType)
        return Results.BadRequest(new { error = "需要 multipart/form-data 请求。" });

    IFormCollection form;
    try { form = await request.ReadFormAsync(); }
    catch (Exception ex) { return Results.BadRequest(new { error = "无法读取上传内容：" + ex.Message }); }

    IFormFile? file = form.Files.Count > 0 ? form.Files[0] : null;
    if (file is null || file.Length == 0)
        return Results.BadRequest(new { error = "没有收到文件。" });

    string extension = Path.GetExtension(file.FileName).ToLowerInvariant();
    if (!allowedExtensions.Contains(extension))
        return Results.BadRequest(new { error = $"不支持的文件类型 {extension}。" });

    // Validate file magic bytes before persisting to disk.
    await using (Stream probe = file.OpenReadStream())
    {
        byte[] header = new byte[16];
        int read = await probe.ReadAsync(header.AsMemory(0, header.Length));
        if (!HasValidMediaMagic(extension, header.AsSpan(0, read)))
            return Results.BadRequest(new { error = $"文件内容与扩展名 {extension} 不匹配。" });
    }

    string baseName = Path.GetFileNameWithoutExtension(file.FileName);
    var safe = new System.Text.StringBuilder(baseName.Length);
    foreach (char c in baseName)
        safe.Append(char.IsLetterOrDigit(c) || c is '-' or '_' or '.' ? c : '_');
    string stored = $"{Guid.NewGuid():N}"[..8] + "-" + safe.ToString().Trim('.', '_') + extension;
    if (stored.Length > 96) stored = stored[..88] + extension;

    string path = Path.Combine(o.UploadDir, stored);
    await using (FileStream stream = File.Create(path))
        await file.CopyToAsync(stream);

    return Results.Ok(new UploadResponse
    {
        Path = path.Replace('\\', '/'),
        Name = file.FileName,
        Size = file.Length,
        Url = "/files/uploads/" + Uri.EscapeDataString(stored)
    });
}).DisableAntiforgery();

// ------------------------------------------------------------------- startup

if (options.PreloadOnStart)
{
    _ = Task.Run(async () =>
    {
        try
        {
            await Task.Delay(500);
            RuntimeHost host = app.Services.GetRequiredService<RuntimeHost>();
            H3Runtime runtime = host.Ensure();
            startupLogger.LogInformation("model pack ready: {Dir}", host.ModelDir);
            _ = runtime;
        }
        catch (Exception ex)
        {
            startupLogger.LogError(ex, "preload on start failed");
        }
    });
}

app.Lifetime.ApplicationStopping.Register(() =>
{
    app.Services.GetRequiredService<JobManager>().Dispose();
    app.Services.GetRequiredService<RuntimeHost>().Dispose();
});

app.Run();

/// <summary>Windows paths read better with forward slashes in JSON and HTML.</summary>
static string Slash(string path) => path.Replace('\\', '/');

/// <summary>
/// The effective video-VAE path. "resident-slow" means the ~9.5 GiB decoder is
/// kept in VRAM between jobs; on a 24 GiB card that can leave no headroom and
/// stall a consecutive generation. "fast" is the safe one-shot default.
/// </summary>
static string VaePathOf(WebUiOptions o) => o.KeepResidentVae ? "resident-slow" : "fast";

static bool HasValidMediaMagic(string ext, ReadOnlySpan<byte> h)
{
    if (h.Length < 4) return false;
    return ext switch
    {
        ".png" => h.Length >= 8 && h[0] == 0x89 && h[1] == 0x50 && h[2] == 0x4E && h[3] == 0x47,
        ".jpg" or ".jpeg" => h[0] == 0xFF && h[1] == 0xD8 && h[2] == 0xFF,
        ".bmp" => h[0] == 0x42 && h[1] == 0x4D,
        ".webp" => h.Length >= 12 && h[0] == 'R' && h[1] == 'I' && h[2] == 'F' && h[3] == 'F' &&
                   h[8] == 'W' && h[9] == 'E' && h[10] == 'B' && h[11] == 'P',
        ".wav" => h.Length >= 12 && h[0] == 'R' && h[1] == 'I' && h[2] == 'F' && h[3] == 'F' &&
                  h[8] == 'W' && h[9] == 'A' && h[10] == 'V' && h[11] == 'E',
        ".flac" => h[0] == 'f' && h[1] == 'L' && h[2] == 'a' && h[3] == 'C',
        ".ogg" => h[0] == 'O' && h[1] == 'g' && h[2] == 'g' && h[3] == 'S',
        ".mp3" => (h[0] == 'I' && h[1] == 'D' && h[2] == '3') || (h[0] == 0xFF && (h[1] & 0xE0) == 0xE0),
        ".mkv" or ".webm" => h[0] == 0x1A && h[1] == 0x45 && h[2] == 0xDF && h[3] == 0xA3,
        ".mp4" or ".mov" or ".m4a" => h.Length >= 8 &&
            ((h[4] == 'f' && h[5] == 't' && h[6] == 'y' && h[7] == 'p') ||
             (h[4] == 'm' && h[5] == 'o' && h[6] == 'o' && h[7] == 'v') ||
             (h[4] == 'w' && h[5] == 'i' && h[6] == 'd' && h[7] == 'e') ||
             (h[4] == 'm' && h[5] == 'd' && h[6] == 'a' && h[7] == 't')),
        _ => false
    };
}
