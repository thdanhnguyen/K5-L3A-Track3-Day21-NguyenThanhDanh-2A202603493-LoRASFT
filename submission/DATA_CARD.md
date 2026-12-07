# Data card · chỉ cho đường tự do

Nhóm đi đường LogiX thì bỏ qua file này. Viết ngắn, mỗi ô 1–3 câu.

## Dữ liệu train
- Nguồn: Dataset công khai trên Hugging Face `truongpdd/vietnamese_poetry` (`https://huggingface.co/datasets/truongpdd/vietnamese_poetry`), xây dựng bằng script tái lập được [free_lucbat/prepare_lucbat.py](../free_lucbat/prepare_lucbat.py) (`seed = 21`).
- License, quyền dùng: Repo Hugging Face hiện chưa khai báo thẻ license (`Card data: None`, không có `README.md`). Nhóm chỉ sử dụng tập con nhỏ (1,060 cặp câu thơ) cho mục đích học tập/nghiên cứu phi thương mại trong buổi lab và không phân phối lại toàn bộ corpus gốc.
- Số example → số row: 1,000 → 1,000 (`mask = last`, 0 dòng bị bỏ qua) · token p50 / p95: 298 / 304 (max 311) · share được tính loss: 7.4%.
- Đã làm sạch gì, bỏ gì, vì sao: Từ 171,188 bài thơ (5 thể loại), lọc lấy 87,609 bài `luc_bat`, cắt bỏ dòng tiêu đề `thơ lục bát:` ở đầu mỗi bài để tránh rò rỉ nhãn/định dạng. Giữ 87,278 bài có ≥ 4 câu, lọc 31,061 cặp 4 câu đầu (L1–B1 → L2–B2) thỏa chặt thi luật lục bát (số tiếng 6–8 thuần Việt, vần chính không lặp từ, luật bằng–trắc chuẩn), khử trùng còn 27,799 bài (mỗi bài tối đa 1 ví dụ) rồi lấy ngẫu nhiên 1,000 train + 60 dev.

## Benchmark
- Đo cái gì, vì sao quan trọng với nhóm: Đo khả năng sáng tác tiếp 2 câu thơ lục bát (1 câu 6 chữ + 1 câu 8 chữ) đúng thi luật tiếng Việt từ 2 câu mở đầu. Đây là bài toán model nhỏ 0.6B hay thất bại khi chỉ dùng prompt vì tokenizer BPE khó đếm tiếng Việt, khó bắt vần và thanh điệu bằng–trắc.
- Nguồn và số item: 60 cặp câu lục bát giữ riêng (`free_lucbat/dev.jsonl`, chấm bằng `free_lucbat/bench_lucbat.py`) · scorer: hàm Python `score(item, reply)` chấm 4 tiêu chí thi luật (mỗi tiêu chí 0.25đ: đúng định dạng 6–8 tiếng & không chép prompt, vần liên cặp B1[8]–L2[6], vần nội cặp L2[6]–B2[6], luật bằng–trắc 2-4-6-8 & đối ngang/huyền ở B2[6]–B2[8]) · ngưỡng PASS: 1.0 (phải đạt đủ cả 4 tiêu chí).
- Vì sao benchmark là held-out: Mỗi bài thơ có `group = poem-<idx>` và chỉ đóng góp tối đa 1 ví dụ; đã kiểm tra khử trùng và lọc n-gram bằng `labkit.custom.overlap` cho kết quả overlap exact / near / group = 0 / 0 / 0. Ngoài ra 100% đáp án gốc của 60 item dev đều tự qua scorer với điểm 1.0.
- Scorer có thể sai ở đâu (đúng mà bị chấm sai, sai mà vẫn qua): *Đúng mà bị chấm sai (FN):* scorer dùng vần chính chặt và luật bằng–trắc chuẩn nên sẽ từ chối thơ dùng vần thông (như `nhau`/`dâu`, `người`/`lời`), lục bát biến thể hoặc điệp từ có chủ ý. *Sai mà vẫn qua (FP):* scorer chỉ kiểm tra hình thức thi luật, không đánh giá ngữ nghĩa, mạch cảm xúc hay độ hay văn học, nên 2 câu vô nghĩa nhưng đúng số tiếng, đúng vần và đúng bằng–trắc vẫn đạt PASS.

## Regression
- Đo thứ gì không được train: LogiX SQL dev (text-to-SQL trên SQLite, prompt few-shot mặc định `--regress logix-sql`) để kiểm tra xem fine-tune LoRA trên thơ lục bát tiếng Việt có làm suy giảm năng lực sinh code/SQL có cấu trúc của `Qwen3-0.6B` hay không.
