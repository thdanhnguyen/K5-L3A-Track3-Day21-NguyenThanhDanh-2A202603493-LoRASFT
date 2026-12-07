# LAB 21 · Báo cáo (1 trang)

Sinh viên: Nguyễn Thành Danh (2A202603493) · Máy: Colab Tesla T4 (15 GB VRAM) · Adapter: live do em tự train (`adapters/lucbat-lora`)
Đường: tự do (dữ liệu và benchmark do em xây dựng: sáng tác tiếp thơ lục bát từ `truongpdd/vietnamese_poetry`) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3A-Track3-Day21-NguyenThanhDanh-2A202603493-LoRASFT` · Thông tin cá nhân: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1DCT0-Qf0t9fIfWuVZ1LfCdU8c0lrVduj?usp=sharing · Công cụ AI đã dùng: Google Antigravity

## 1 · Mask audit
Chỉ đúng 2 câu thơ lục bát viết tiếp kèm token dừng `<|im_end|>` của lượt assistant được tính loss (`24 / 303` token ở dòng mẫu `lb-train-0000`, trung bình `7.4%` trên toàn bộ `1,000` dòng). Toàn bộ system prompt (luật thơ lục bát), 2 câu mở đầu của user và khối `<think></think>` bị mask (`-100`) để model không học thuộc đề bài mà tập trung học sinh câu nối tiếp và điểm dừng. Kiểm tra held-out trên 60 item dev đạt overlap `0 / 0 / 0` (exact / near 8-gram / same group).

## 2 · Train
Config: LoRA `r=16`, `α=32`, `target_modules=all-linear`, `dropout=0.05`, `lr=2e-4`, `epochs=1.0`, `effective_batch=8`, `10,092,544` trainable params (`1.67%`) · rows: `1,000` (0 bị bỏ qua) · thời gian: `5.1` phút (`125` steps, Tesla T4 fp16).
Train loss giảm từ `4.8848` (step 5) xuống `3.7715` (step 125, trung bình `4.056`), chỉ phản ánh token tiếp theo trở nên dễ đoán hơn trên phân bố train, không đảm bảo model tuân thủ đủ đồng thời số tiếng 6–8, vần chính và luật bằng–trắc trên tập dev nên không dùng loss để kết luận.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few (4-shot) | 0.00 | — (0 solved; mean_score 0.0347, 550 prompt tok/call) |
| adapted | zero | 0.00 | — (0 solved; mean_score 0.1319, 274 prompt tok/call) |
| regression: contract còn lại (LogiX SQL) | base → adapted | 0.13 → 0.00 | delta = -0.1333 (format 0.69 → 0.00) |

Kết luận: Theo ngưỡng PASS chặt (`score = 1.0`, phải thỏa đồng thời cả 4 ràng buộc: 6–8 tiếng, vần liên cặp, vần nội cặp và bằng–trắc), **LoRA SFT chưa thắng base** vì cả hai đều đạt `pass^3 = 0.00` (và `pass^1 = 0.00`). Tuy nhiên ở phân tích từng tiêu chí phụ, `adapted (zero)` tăng gấp ~3.8× `mean_score` (`0.0347 → 0.1319`) và tăng tỉ lệ đúng định dạng 2 câu 6–8 tiếng từ `12.2%` (`22/180`) lên `46.1%` (`83/180`) trong khi cắt giảm một nửa token prompt (`550 → 274`); nút thắt là vần chính (`1.1%–1.7%`) và bằng–trắc (`3.9%`) vẫn rất thấp do tokenizer BPE của `Qwen3-0.6B` không mã hóa trực tiếp âm vị/thanh điệu tiếng Việt. Đổi lại, năng lực ngoài miền Train (LogiX SQL) bị **suy giảm nặng (catastrophic forgetting)**: `pass^3` tụt từ `0.13` xuống `0.00` do hỏng hoàn toàn định dạng khối ```` ```sql ```` (`format: 0.69 → 0.00`).

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF, 30 task) | — | 0.00 (mean_score 0.1222, format_6_8 46.7%) |
| `custom-f16.gguf` | 1198.2 | 0.00 (mean_score 0.1167, format_6_8 45.6%) |
| `custom-Q8_0.gguf` | 639.4 | 0.00 (mean_score 0.1083, format_6_8 40.0%) |
| `custom-Q4_K_M.gguf` | 396.7 | 0.00 (mean_score 0.1306, format_6_8 47.8%) |

Chat template (`4,168` ký tự) được nhúng đầy đủ trong GGUF và số `prompt_tokens_per_call` khớp chính xác `274` ở cả HF lẫn 3 bản GGUF qua `llama-server --jinja`. Quantize xuống `Q4_K_M` (nhỏ hơn ~3×) không làm mất điểm so với trước export (`pass^k` đều `0.00`, `mean_score` và `format_6_8` giữ ổn định trong biên độ nhiễu sampling).

## 5 · Điều em chưa chắc
Phép đo mới được em chạy trên 60 item dev (30 item cho bước export), `k = 3`, với một cấu hình LoRA cố định (`1` epoch, `1,000` mẫu, `seed = 21`); em chưa thử tăng số mẫu/epoch, hạ learning rate hay trộn dữ liệu tổng quát để giảm quên SQL. Ngoài ra, bộ chấm thi luật chỉ đo hình thức chặt (vần chính, bằng–trắc chuẩn) nên vừa loại vần thông hợp lệ trong thơ Việt, vừa không đo được ngữ nghĩa hay độ hay nghệ thuật của câu thơ.
