use std::fs::File;
use std::sync::Arc;

use arrow_array::builder::{
    BooleanBuilder, Float32Builder, Int16Builder, ListBuilder, StringBuilder, UInt16Builder,
    UInt32Builder, UInt64Builder, UInt8Builder,
};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

#[derive(Debug, Clone)]
pub struct DatasetARow {
    pub fen_canonical: String,
    pub board_tokens: Vec<u8>,
    pub castling_ep: u8,
    pub source: String,
    pub wdl: Vec<f32>,
    pub has_wdl: bool,
    pub policy_ids: Vec<i16>,
    pub policy_probs: Vec<f32>,
    pub policy_is_hard: bool,
    pub has_policy: bool,
    pub motif_mask: u32,
    pub has_motif: bool,
    pub mate_in: u8,
    pub phase: u8,
    pub src_depth: u8,
    pub src_npv: u8,
    pub puzzle_id: String,
    pub puzzle_rating: u16,
    pub pk_hash: u64,
    pub split: String,
}

pub fn dataset_a_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("fen_canonical", DataType::Utf8, false),
        Field::new(
            "board_tokens",
            DataType::List(Arc::new(Field::new("item", DataType::UInt8, true))),
            false,
        ),
        Field::new("castling_ep", DataType::UInt8, false),
        Field::new("source", DataType::Utf8, false),
        Field::new(
            "wdl",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
        Field::new("has_wdl", DataType::Boolean, false),
        Field::new(
            "policy_ids",
            DataType::List(Arc::new(Field::new("item", DataType::Int16, true))),
            false,
        ),
        Field::new(
            "policy_probs",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
        Field::new("policy_is_hard", DataType::Boolean, false),
        Field::new("has_policy", DataType::Boolean, false),
        Field::new("motif_mask", DataType::UInt32, false),
        Field::new("has_motif", DataType::Boolean, false),
        Field::new("mate_in", DataType::UInt8, false),
        Field::new("phase", DataType::UInt8, false),
        Field::new("src_depth", DataType::UInt8, false),
        Field::new("src_npv", DataType::UInt8, false),
        Field::new("puzzle_id", DataType::Utf8, false),
        Field::new("puzzle_rating", DataType::UInt16, false),
        Field::new("pk_hash", DataType::UInt64, false),
        Field::new("split", DataType::Utf8, false),
    ]))
}

pub fn write_parquet_rows(path: &str, rows: &[DatasetARow]) -> Result<(), Box<dyn std::error::Error>> {
    let schema = dataset_a_schema();
    let file = File::create(path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))?;

    for chunk in rows.chunks(50_000) {
        let mut fen_b = StringBuilder::new();
        let mut bt_b = ListBuilder::new(UInt8Builder::new());
        let mut cep_b = UInt8Builder::new();
        let mut src_b = StringBuilder::new();
        let mut wdl_b = ListBuilder::new(Float32Builder::new());
        let mut hwdl_b = BooleanBuilder::new();
        let mut pid_b = ListBuilder::new(Int16Builder::new());
        let mut pprob_b = ListBuilder::new(Float32Builder::new());
        let mut phard_b = BooleanBuilder::new();
        let mut hpol_b = BooleanBuilder::new();
        let mut mmask_b = UInt32Builder::new();
        let mut hmotif_b = BooleanBuilder::new();
        let mut mate_b = UInt8Builder::new();
        let mut phase_b = UInt8Builder::new();
        let mut sdepth_b = UInt8Builder::new();
        let mut snpv_b = UInt8Builder::new();
        let mut puzid_b = StringBuilder::new();
        let mut puzrat_b = UInt16Builder::new();
        let mut pk_b = UInt64Builder::new();
        let mut split_b = StringBuilder::new();

        for r in chunk {
            fen_b.append_value(&r.fen_canonical);
            for &t in &r.board_tokens {
                bt_b.values().append_value(t);
            }
            bt_b.append(true);
            cep_b.append_value(r.castling_ep);
            src_b.append_value(&r.source);
            for &w in &r.wdl {
                wdl_b.values().append_value(w);
            }
            wdl_b.append(true);
            hwdl_b.append_value(r.has_wdl);
            for &id in &r.policy_ids {
                pid_b.values().append_value(id);
            }
            pid_b.append(true);
            for &p in &r.policy_probs {
                pprob_b.values().append_value(p);
            }
            pprob_b.append(true);
            phard_b.append_value(r.policy_is_hard);
            hpol_b.append_value(r.has_policy);
            mmask_b.append_value(r.motif_mask);
            hmotif_b.append_value(r.has_motif);
            mate_b.append_value(r.mate_in);
            phase_b.append_value(r.phase);
            sdepth_b.append_value(r.src_depth);
            snpv_b.append_value(r.src_npv);
            puzid_b.append_value(&r.puzzle_id);
            puzrat_b.append_value(r.puzzle_rating);
            pk_b.append_value(r.pk_hash);
            split_b.append_value(&r.split);
        }

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(fen_b.finish()),
                Arc::new(bt_b.finish()),
                Arc::new(cep_b.finish()),
                Arc::new(src_b.finish()),
                Arc::new(wdl_b.finish()),
                Arc::new(hwdl_b.finish()),
                Arc::new(pid_b.finish()),
                Arc::new(pprob_b.finish()),
                Arc::new(phard_b.finish()),
                Arc::new(hpol_b.finish()),
                Arc::new(mmask_b.finish()),
                Arc::new(hmotif_b.finish()),
                Arc::new(mate_b.finish()),
                Arc::new(phase_b.finish()),
                Arc::new(sdepth_b.finish()),
                Arc::new(snpv_b.finish()),
                Arc::new(puzid_b.finish()),
                Arc::new(puzrat_b.finish()),
                Arc::new(pk_b.finish()),
                Arc::new(split_b.finish()),
            ],
        )?;
        writer.write(&batch)?;
    }

    writer.close()?;
    Ok(())
}

pub fn read_parquet_rows(path: &str) -> Result<Vec<DatasetARow>, Box<dyn std::error::Error>> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int16Type, UInt8Type};

    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;
    let mut rows = Vec::new();

    for batch_res in reader {
        let batch = batch_res?;
        let fen_col = batch.column(0).as_string::<i32>();
        let bt_col = batch.column(1).as_list::<i32>();
        let cep_col = batch.column(2).as_primitive::<UInt8Type>();
        let src_col = batch.column(3).as_string::<i32>();
        let wdl_col = batch.column(4).as_list::<i32>();
        let hwdl_col = batch.column(5).as_boolean();
        let pid_col = batch.column(6).as_list::<i32>();
        let pprob_col = batch.column(7).as_list::<i32>();
        let phard_col = batch.column(8).as_boolean();
        let hpol_col = batch.column(9).as_boolean();
        let mmask_col = batch.column(10).as_primitive::<arrow_array::types::UInt32Type>();
        let hmotif_col = batch.column(11).as_boolean();
        let mate_col = batch.column(12).as_primitive::<UInt8Type>();
        let phase_col = batch.column(13).as_primitive::<UInt8Type>();
        let sdepth_col = batch.column(14).as_primitive::<UInt8Type>();
        let snpv_col = batch.column(15).as_primitive::<UInt8Type>();
        let puzid_col = batch.column(16).as_string::<i32>();
        let puzrat_col = batch.column(17).as_primitive::<arrow_array::types::UInt16Type>();
        let pk_col = batch.column(18).as_primitive::<arrow_array::types::UInt64Type>();
        let split_col = batch.column(19).as_string::<i32>();

        for i in 0..batch.num_rows() {
            let bt_arr = bt_col.value(i);
            let bt_vals = bt_arr.as_primitive::<UInt8Type>().values().to_vec();

            let wdl_arr = wdl_col.value(i);
            let wdl_vals = wdl_arr.as_primitive::<Float32Type>().values().to_vec();

            let pid_arr = pid_col.value(i);
            let pid_vals = pid_arr.as_primitive::<Int16Type>().values().to_vec();

            let pprob_arr = pprob_col.value(i);
            let pprob_vals = pprob_arr.as_primitive::<Float32Type>().values().to_vec();

            rows.push(DatasetARow {
                fen_canonical: fen_col.value(i).to_string(),
                board_tokens: bt_vals,
                castling_ep: cep_col.value(i),
                source: src_col.value(i).to_string(),
                wdl: wdl_vals,
                has_wdl: hwdl_col.value(i),
                policy_ids: pid_vals,
                policy_probs: pprob_vals,
                policy_is_hard: phard_col.value(i),
                has_policy: hpol_col.value(i),
                motif_mask: mmask_col.value(i),
                has_motif: hmotif_col.value(i),
                mate_in: mate_col.value(i),
                phase: phase_col.value(i),
                src_depth: sdepth_col.value(i),
                src_npv: snpv_col.value(i),
                puzzle_id: puzid_col.value(i).to_string(),
                puzzle_rating: puzrat_col.value(i),
                pk_hash: pk_col.value(i),
                split: split_col.value(i).to_string(),
            });
        }
    }
    Ok(rows)
}
