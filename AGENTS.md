]633;E;cat /tmp/AGENTS.main.md;316dcc88-459c-4171-bc51-374f7c82fcab]633;C# Quy tắc cho agent làm việc trong repo này

## Handoff: ghi sau mỗi task

Sau mỗi task có thay đổi repo hoặc có run mới, tạo hoặc cập nhật `handoff/week<N>/<ten>.md` ngay trong task đó. Task chỉ hỏi đáp thì không cần.

- `<N>` là số tuần theo kế hoạch (`plan/week<N>.md` trên branch `plans`). `<ten>` là `khang`, `dat`, `cuong` hoặc `phat`. Không rõ tuần hay người làm thì hỏi, đừng đoán.
- Mỗi người một file mỗi tuần. Đã có file thì sửa hoặc thêm vào đó, bỏ thông tin đã cũ. Không tạo thư mục theo tên.
- Tối thiểu phải có:
  - Đã làm hoặc chạy gì.
  - Link saved version Kaggle, nếu có chạy.
  - Kết luận một dòng và link tới `reports/week<N>/<Ten>.md` (chưa có report thì ghi rõ).
  - Còn dở gì, bước tiếp theo.
- Thêm mục "Chạy lại" khi cần nhiều hơn việc mở link rồi bấm chạy.
- `handoff/` chỉ chứa file `.md`. Script, notebook và file số liệu nhỏ của riêng tuần đó để ở `scripts/week<N>/<ten>/`, handoff link tới đó.
- Bảng số và nhận xét để ở `reports/`, handoff không chép lại.
- Không commit: ZIP kết quả, model, `resume.pt`, file chứa câu của dữ liệu (như `predictions.tsv`), notebook tải về kèm output, mật khẩu, API key, token.
- Chỉ ghi điều đã kiểm chứng; chưa kiểm thì ghi là chưa.

Mẫu:

```markdown
# Tuần <N>, <Ten>: <hướng làm>

- **Đã làm:**
- **Kaggle:**
- **Kết luận:** ... ([report](../../reports/week<N>/<Ten>.md))
- **Còn dở:**
```


## Báo cáo triển khai


After every material repository change, update `docs/IMPLEMENTATION_REPORT.tex` in the same task.

A material change includes data or split changes, preprocessing/model/metric changes, artifact or submission-contract changes, notebook or Streamlit behavior changes, dependency/environment changes, and new validation results.

For each update:

1. Bump the report version and `Last updated` date when the documented state changes.
2. Update the relevant current-state section; do not leave superseded facts presented as current.
3. Append one dated entry under `Change log` containing scope, files, evidence/tests, generated artifact name/version/size, known limitations, and the next action.
4. Record facts supported by repository state or observed tool output. Mark inferences and unresolved external rules explicitly.
5. Do not include raw private contexts, credentials, tokens, or uncommitted personal paths beyond repository-relative paths.
6. Do not include SHA values or other cryptographic hashes in the report. Keep such values in machine-readable metadata only.
7. Run `git diff --check` and a LaTeX build when a TeX engine is available. If LaTeX is unavailable or blocked, report that limitation rather than claiming a successful PDF build.

Small typo-only edits that do not change behavior may be grouped into the next material report entry.
