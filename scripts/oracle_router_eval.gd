extends SceneTree
## Runs ORACLE's real hand-written router on every question in data/questions.csv and writes
## what it would do to results/oracle_router_predictions.csv.
##
## ORACLE's decision (scripts/assistant/oracle_logic.gd in the Last Station project):
##   1. KnowledgeRetriever.retrieve() ranks the manual pages for the question (keyword scoring).
##   2. OracleLogic.is_rule_question() is true if one of the top 2 pages is a rule page
##      (power_order, oxygen_table, comms_formula, cooling_formula, reboot_code).
## For a 6-label comparison, the predicted label is the first rule page among the top 2, else "general".
##
## Run (needs Godot 4 and a checkout of the Last Station project, imported once):
##   godot --headless --path <path to last-station> -s <this script> -- <questions.csv> <output.csv>

var records: Array = []


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 2:
		push_error("usage: -- <questions.csv> <output.csv>")
		quit(1)
		return
	Rules.level = Rules.LEVEL_ENGINEER
	Rules.adapt = 0
	records = KnowledgeBase.load_records()

	var input := FileAccess.open(args[0], FileAccess.READ)
	var output := FileAccess.open(args[1], FileAccess.WRITE)
	if input == null or output == null:
		push_error("cannot open input or output file")
		quit(1)
		return

	var header := input.get_csv_line()
	var col_id := header.find("id")
	var col_question := header.find("question")
	output.store_csv_line(PackedStringArray(["id", "oracle_label", "oracle_is_rule", "top_pages"]))

	var count := 0
	while not input.eof_reached():
		var row := input.get_csv_line()
		if row.size() <= col_question:
			continue
		var question := OracleLogic.sanitize_question(row[col_question])
		var excerpts := KnowledgeRetriever.retrieve(question, records)
		var is_rule := OracleLogic.is_rule_question(excerpts)
		var label := "general"
		if is_rule:
			for i in mini(2, excerpts.size()):
				if OracleLogic.RULE_IDS.has(excerpts[i]["id"]):
					label = String(excerpts[i]["id"])
					break
		var top: Array[String] = []
		for e in excerpts:
			top.append(String(e["id"]))
		output.store_csv_line(PackedStringArray([row[col_id], label, str(is_rule), "|".join(top)]))
		count += 1
	output.close()
	print("ORACLE router evaluated %d questions" % count)
	quit(0)
