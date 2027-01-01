# melli — بات بله با Qwen3-VL-8B

این ریپازیتوری یک بات بله می‌سازد که با **Qwen3-VL-8B-Instruct** روی CPU و از طریق
`llama.cpp` اجرا می‌شود. بات می‌تواند متن و تصویر را دریافت کند، تصویر را از سرور
بله دانلود کند و پاسخ فارسی بدهد.

> **مهم:** کرون GitHub Actions یک سرویس همیشه‌روشن نیست. رانر میزبانی GitHub نیز
> برای اجرای راحت مدل ۸B روی CPU معمولاً کافی نیست. این پروژه برای تست قابل
> اجراست؛ برای استفادهٔ پایدار، یک **self-hosted runner** همیشه‌روشن با RAM و دیسک
> کافی لازم است. اجرای ۸B روی CPU نیز کند است و زمان پاسخ به تعداد هسته و تصویر
> بستگی دارد. کرون هر ۶ ساعت، long-polling را برای بیشتر بازهٔ شش‌ساعته نگه
> می‌دارد؛ پیام‌هایی که در فاصلهٔ اجرا می‌آیند در صف بله (تا ۲۴ ساعت) می‌مانند.

## امکانات

- دریافت آپدیت با `getUpdates` و long-polling، بدون وب‌هوک.
- پاسخ به `/start` و `/help`.
- پردازش متن با مدل محلی.
- دریافت عکس با انتخاب بزرگ‌ترین `PhotoSize`، فراخوانی `getFile` و دانلود فایل.
- پشتیبانی از سندهای تصویری (JPG، PNG، WebP و ...) در کنار عکس.
- تغییر اندازه و تبدیل تصویر به JPEG، سپس ارسال base64 به سرور ویژن مدل.
- ذخیرهٔ offset پس از هر پیام پردازش‌شده و commit کردن آن در شاخهٔ اصلی.
- کش کردن مدل و باینری بین اجراهای GitHub Actions.

## فایل‌های اصلی

```text
.github/workflows/bale-qwen3vl.yml   زمان‌بندی و اجرای GitHub Actions
.github/workflows/tests.yml          تست‌های خودکار روی push و pull request
bot/main.py                         حلقهٔ بات و منطق پیام‌ها
bot/bale.py                         کلاینت API بله
bot/model.py                        راه‌اندازی llama-server و کلاینت مدل
bot/images.py                       آماده‌سازی تصویر برای مدل
scripts/bootstrap.sh                دانلود llama.cpp و فایل‌های GGUF
state/bale_state.json               offset و آخرین زمان اجرا
```

## راه‌اندازی در GitHub

### ۱. توکن بات بله

بات را با `@BotFather` در بله بسازید و توکن را در GitHub اضافه کنید:

**Settings → Secrets and variables → Actions → New repository secret**

نام secret:

```text
BALE_BOT_TOKEN
```

توکن را در README، کد یا پیام چت قرار ندهید.

### ۲. انتخاب رانر

به‌صورت پیش‌فرض workflow از `ubuntu-latest` استفاده می‌کند تا همان درخواست
اجرای محلی در GitHub Actions را دنبال کند. برای اجرای واقعی و پایدار مدل ۸B،
توصیه می‌شود یک runner خودمانی روی یک ماشین Ubuntu همیشه‌روشن نصب کنید و
repository variable زیر را بسازید:

```text
Name:  BALE_RUNNER_LABELS
Value: ["self-hosted", "linux", "x64"]
```

Actions runner خودمانی را قبل از استفاده به آخرین نسخه به‌روز کنید. ماشین runner
بهتر است حداقل **۱۶ گیگابایت RAM** و **۳۰ گیگابایت فضای آزاد دیسک** داشته باشد؛
۳۲ گیگابایت RAM برای اجرای راحت‌تر پیشنهاد می‌شود. مدل Q4 و
projector تصویری Q8 روی هم تقریباً ۵٫۸ گیگابایت هستند، اما بارگذاری مدل، context
و حافظهٔ سیستم اضافی هم نیاز دارند. اگر از runner میزبانی GitHub استفاده می‌کنید،
پیش از دانلود مدل ظرفیت RAM و دیسک را در لاگ بررسی کنید.

> برای ریپازیتوری عمومی، self-hosted runner را فقط روی ماشینی قابل اعتماد نصب
> کنید و اجازهٔ اجرای workflow را به افراد غیرمعتمد ندهید.

### ۳. فعال کردن زمان‌بندی

فایل workflow فقط زمانی طبق `schedule` اجرا می‌شود که روی **شاخهٔ پیش‌فرض**
(در این پروژه `main`) باشد. بنابراین پس از merge کردن این شاخه به `main`، workflow
را در تب **Actions** فعال کنید. زمان‌بندی:

```text
17 */6 * * *    # 00:17, 06:17, 12:17 و 18:17 به وقت UTC
```

برای تست دستی، **Actions → Bale + Qwen3-VL (CPU) → Run workflow** را انتخاب کنید.
گزینهٔ `once` فقط آپدیت‌های فعلی صف را پردازش می‌کند و خارج می‌شود.

اولین اجرا فایل‌های مدل را دانلود می‌کند و ممکن است چند دقیقه طول بکشد. در صورت
موفقیت ذخیرهٔ cache، اجراهای بعدی از آن استفاده می‌کنند.

## حالت محلی

نیازها: Ubuntu/Linux، Python 3.11، `curl` و کتابخانهٔ `libgomp1`.

```bash
sudo apt-get update && sudo apt-get install -y curl ca-certificates libgomp1
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash scripts/bootstrap.sh

# توکن را فقط در محیط محلی خودتان تنظیم کنید:
export BALE_BOT_TOKEN='token-from-botfather'

# پردازش صف فعلی و خروج:
.venv/bin/python -m bot.main --once

# یا پنج دقیقه long-polling برای تست:
.venv/bin/python -m bot.main --run-seconds 300
```

برای اجرا بدون دانلود مجدد، مسیرها به‌صورت پیش‌فرض در `.cache` هستند. متغیرهای
زیر هم قابل تنظیم‌اند:

| متغیر | کاربرد |
| --- | --- |
| `MODEL_SERVER_URL` | اگر ست شود، به جای راه‌اندازی مدل، به سرور OpenAI-compatible موجود متصل می‌شود |
| `MODEL_PATH` / `MMPROJ_PATH` | مسیر مدل اصلی و projector تصویری |
| `LLAMA_SERVER` | مسیر باینری `llama-server` |
| `MODEL_CONTEXT_SIZE` | اندازهٔ context؛ پیش‌فرض `8192` |
| `MODEL_IMAGE_MAX_TOKENS` | سقف توکن‌های هر تصویر؛ پیش‌فرض `2048` |
| `MODEL_THREADS` | تعداد رشته‌های CPU |
| `BOT_RUN_SECONDS` | مدت long-polling در اجرای محلی |
| `BOT_ONCE=true` | پردازش صف و خروج |
| `BALE_API_BASE` / `BALE_FILE_BASE` | آدرس endpoint جایگزین بله برای تست |

## وضعیت و فعالیت ریپازیتوری عمومی

`state/bale_state.json` شامل `offset` و `last_run` است. offset بعد از هر پیام
پردازش‌شده ذخیره می‌شود؛ پیام‌های تازه‌ای که بعد از پایان بازهٔ long-polling
می‌رسند برای اجرای بعدی باقی می‌مانند. پس از اجرای زمان‌بندی
(و اجرای دستی روی `main`) workflow یک commit با برچسب `[skip ci]` می‌سازد و آن را
push می‌کند. این کار هم offset را بین اجراهای fresh VM حفظ می‌کند و هم فعالیت
ریپازیتوری را حفظ می‌کند. برای این کار `contents: write` لازم است و push ربات نباید
توسط branch protection مسدود شود.

در ریپازیتوری عمومی، GitHub ممکن است scheduled workflow را بعد از ۶۰ روز بدون
فعالیت غیرفعال کند. اگر وضعیت workflow به `disabled_inactivity` تغییر کرد، از تب
Actions آن را دوباره Enable کنید. همچنین scheduled workflow روی forkها به‌صورت
پیش‌فرض غیرفعال است.

## تست‌ها

```bash
.venv/bin/python -m unittest discover -v
```

تست‌ها با HTTP و مدل mock کار می‌کنند و توکن واقعی یا دانلود مدل نیاز ندارند.

## عیب‌یابی

- **`libgomp.so.1`:** بستهٔ `libgomp1` را نصب کنید.
- **No space left on device:** مدل و cache نزدیک به ۶ گیگابایت جا می‌خواهند؛ فضای
  دیسک runner را افزایش دهید یا runner بزرگ‌تر انتخاب کنید.
- **Workflow در صف می‌ماند:** runner خودمانی آفلاین است یا برچسب‌ها با
  `BALE_RUNNER_LABELS` مطابقت ندارند.
- **Schedule اجرا نمی‌شود:** فایل workflow باید روی شاخهٔ پیش‌فرض باشد و workflow
  غیرفعال نشده باشد.
- **تصویر پشتیبانی نمی‌شود:** مطمئن شوید `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`
  همراه مدل اصلی بارگذاری شده است؛ بدون آن مدل فقط متن را می‌فهمد.
- **پاسخ تکراری:** اگر push وضعیت ناموفق باشد، offset بین اجراها ذخیره نمی‌شود.
  لاگ مرحلهٔ `Save polling state` را بررسی کنید.

مدل‌های زبانی ممکن است اشتباه کنند؛ برای اطلاعات حساس یا پزشکی/قانونی پاسخ مدل
را تأیید کنید.

## منابع

- [مستندات API بله](https://docs.bale.ai/)
- [فایل‌های رسمی Qwen3-VL-8B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF)
- [مخزن llama.cpp](https://github.com/ggml-org/llama.cpp)
