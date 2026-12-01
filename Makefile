.PHONY: smoke tables figures paper proofs clean
smoke:
	python tests/smoke.py
tables:
	python paper/scripts/make_tables.py . paper/tables
	python paper/scripts/make_tables_v2.py . paper/tables
figures:
	python paper/scripts/make_figures.py . paper/figures
paper: tables figures
	cd paper && latexmk -pdf main.tex
proofs:
	python theory_proofs/lemma1_sympy.py
	python theory_proofs/limit_sympy.py
	python theory_proofs/identity_sympy.py
	python theory_proofs/r_limit_numeric.py
	python theory_proofs/h2_angles.py
clean:
	cd paper && latexmk -c
