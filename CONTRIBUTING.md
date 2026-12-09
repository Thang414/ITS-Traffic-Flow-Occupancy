# Quy ước làm việc

## Nhánh
- Không push thẳng lên `main`. Mỗi task Jira một nhánh, tạo từ `main` mới nhất:
  `ITS-<số>-mo-ta-ngan` (chữ thường, không dấu, nối bằng `-`). Ví dụ: `ITS-27-dem-2-chieu`.
- Xong việc thì mở Pull Request vào `main`, điền đủ mẫu PR.

## Commit
- Bắt đầu bằng mã task: `ITS-27: thêm đếm 2 chiều theo lớp`.
- Mỗi commit một thay đổi có nghĩa; không commit video, weights (`*.pt`), dataset.

## Merge
- PR cần CI xanh (ruff + pytest) và 1 người duyệt.
- Dùng **Squash and merge**, xóa nhánh sau khi merge.
- Merge xong thì chuyển task Jira sang Done.

## Trước khi mở PR
```bash
git checkout main && git pull
git checkout ITS-<số>-... && git rebase main
ruff check . && pytest -q
```
