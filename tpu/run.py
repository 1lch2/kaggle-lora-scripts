run([PYTHON, BASE / "trainer.py", sys.executable, config_path, str(expected_steps),
     str(sum(g["count"] for g in PLAN["groups"]))])
report = json.loads((folder / "verification.json").read_text())
print("完成单芯片训练", report["updates"], "步，平均 loss", sum(report["losses"]) / expected_steps)
print(report["checkpoint"])
