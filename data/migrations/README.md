`NNN-name.sql`, run once, in order, each in its own transaction. Never edit one that has shipped.
Plain `CREATE … IF NOT EXISTS` belongs in `../schema.sql` instead.
