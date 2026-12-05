"""Apply the published no-premature-STOP rule in addition to the original aggregate code."""
from pathlib import Path
import score_transfer as assay


def gate(result):
    rates=result["rates"]["E6"]
    return bool(result["valid"] and result["statistical"]["net"]>=1 and not result["lost"]
                and rates["false_go"]["yes"]==0 and rates["premature_stop"]["yes"]==0)


if __name__=="__main__":
    data=assay.summary()
    previous=data["practical_gate"]
    data["practical_gate"]=gate(data)
    data["registered_gate_parity"]={
        "pre_amendment_aggregate":previous,"original_registration_gate":data["practical_gate"],
        "E6_false_GO":data["rates"]["E6"]["false_go"]["yes"],
        "E6_premature_STOP":data["rates"]["E6"]["premature_stop"]["yes"],
        "S0_false_GO":data["rates"]["S0"]["false_go"]["yes"],
        "S0_premature_STOP":data["rates"]["S0"]["premature_stop"]["yes"]}
    assay.save(assay.ROOT/"transfer-score.json",data)
    assay.report(data)
    report=assay.ROOT/"README.md"
    p=data["registered_gate_parity"]
    note=(f"На STOP-проходах преждевременных реакций до первого оптического сигнала было "
          f"{p['S0_premature_STOP']}/12 у S0 и {p['E6_premature_STOP']}/12 у E6. "
          "Зарегистрированное условие E6 требует одновременно нуля преждевременных STOP и ложных GO. "
          "[Сверка определения критерия](SCORER_PARITY.md)")
    report.write_text(report.read_text().replace("## Физическое действие и цена задержки",note+"\n\n## Физическое действие и цена задержки"))
