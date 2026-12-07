# Mask audit · đường tự do · data/custom/train.jsonl · row lb-train-0000

## Phần được tính loss (24 / 303 token)

```text
nắng vàng rực rỡ gieo vần
vai em trong nắng hóa thân hoa đào<|im_end|>
```

## Phần chỉ là context (trích)

```text
 1 câu 8 chữ) tuân thủ chặt luật lục bát:
- Chữ thứ 6 của câu lục viết tiếp hiệp vần với chữ thứ 8 của câu bát mở đầu, và hiệp vần với chữ thứ 6 của câu bát viết tiếp (không lặp lại nguyên từ).
- Luật bằng–trắc: câu lục có chữ 2 bằng, 4 trắc, 6 bằng; câu bát có chữ 2 bằng, 4 trắc, 6 bằng, 8 bằng (chữ 6 và chữ 8 khác thanh ngang/huyền).
Chỉ trả về đúng 2 câu thơ viết tiếp trên 2 dòng, không giải thích hay thêm tiêu đề.<|im_end|>
<|im_start|>user
Viết tiếp 2 câu thơ lục bát cho 2 câu sau:
xuân về hoa nở reo ca
ngàn con én liệng trên tà áo xuân<|im_end|>
<|im_start|>assistant
<think>

</think>



```

| Kiểm tra | Kết quả |
|---|---|
| examples → rows | 1000 → 1000 (mask last) |
| tokens per row (p50 / p95 / max) | 298 / 304 / 311 |
| supervised share of all tokens | 7.4% |
| rows skipped | 0 |
| this row: supervised tokens | 24 / 303 |
| tool results supervised? | False |
| benchmark | 60 items · scorer python score() |
| overlap train ↔ bench (exact / near / same group) | 0 / 0 / 0 |

## Nhận xét của bạn

Dữ liệu train (`data/custom/train.jsonl`, 1,000 dòng) và tập benchmark (`free_lucbat/bench_lucbat.py`, 60 item) được lọc sạch từ dataset công khai `truongpdd/vietnamese_poetry` (cắt bỏ dòng tiêu đề `thơ lục bát:` để tránh lộ định dạng và lọc đúng thi luật 6–8, vần chính, bằng–trắc). Khi kiểm tra mask với `--mask last`, chỉ đúng 2 câu thơ lục bát viết tiếp kèm token kết thúc `<|im_end|>` mang loss (24 / 303 token ở dòng mẫu; trung bình 7.4% trên toàn tập), còn toàn bộ system prompt (luật thơ), 2 câu mở đầu của user và khung `<think></think>` đều bị mask (`-100`). Việc loại phần context khỏi loss giúp model tập trung học cách sinh 2 câu tiếp theo và biết dừng đúng chỗ thay vì lãng phí dung lượng học thuộc đề bài hay tự bịa đầu vào. Mỗi bài thơ chỉ đóng góp tối đa 1 cặp câu và tách theo `group = poem-<idx>`, nên kiểm tra rò rỉ train ↔ benchmark đạt tuyệt đối `0 / 0 / 0` (exact / near 8-gram / same group), đảm bảo tập dev hoàn toàn held-out.
