"use strict";

const wheelSpecFields = {
  max_torque_Nm: "torque",
  spin_inertia_kg_m2: "wheel-inertia",
  max_speed_rad_s: "speed",
};

function wheelPicker(actuator) {
  const products = state.options.reaction_wheel_products ?? [];
  if (!products.length) return "";
  const product = products.find((p) => p.id === actuator.wheel_product_id);
  const items = [["", "직접 설정"], ...products.map((p) => [p.id, p.manufacturer + " " + p.model])];
  state.manualWheelSpecs = state.options.reaction_wheel_custom ?? actuator.wheel;
  const info = product ? wheelProductInfo(product) : "";
  return select("wheel-product", "반작용휠 제품", items, product?.id ?? "") +
    `<p id="wheel-product-info" class="hint" aria-live="polite"${product ? "" : " hidden"}>${info}</p>`;
}

function wheelSourceLink(url, label) {
  if (typeof url !== "string" || !/^https?:\/\//i.test(url)) return "";
  return '<a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' + esc(label) + "</a>";
}

function wheelProductInfo(product) {
  const specs = product.specifications;
  const ratings = [];
  if (specs.momentum_mNms != null) {
    const rpm = specs.momentum_at_rpm != null ? " (" + fmt(specs.momentum_at_rpm) + " rpm)" : "";
    ratings.push("정격 각운동량 " + specs.momentum_mNms + " mN·m·s" + rpm);
  }
  if (specs.max_speed_rpm != null) ratings.push("최대 속도 " + fmt(specs.max_speed_rpm) + " rpm");
  if (specs.torque_at_rated_momentum_mNm != null) {
    ratings.push("정격 각운동량에서의 토크 " + specs.torque_at_rated_momentum_mNm + " mN·m");
  }
  const details = [];
  if (ratings.length) details.push(esc(ratings.join(" · ")) + ".");
  if (product.notes) details.push(esc(product.notes));
  if (Object.keys(wheelSpecFields).some((key) => product.wheel[key] == null)) {
    details.push("미확인 제원은 빈칸에 직접 입력하세요.");
  }
  details.push(wheelSourceLink(product.source_url, "제조사 제원"));
  if (product.inertia_source_url && product.inertia_source_url !== product.source_url) {
    details.push(wheelSourceLink(product.inertia_source_url, "회전자 관성 출처"));
  }
  return details.filter(Boolean).join(" ");
}

function changeWheelProduct() {
  const picker = get("wheel-product");
  const product = state.options.reaction_wheel_products.find((item) => item.id === picker.value);
  if (!(picker.dataset.previousProduct ?? state.settings.actuator.wheel_product_id)) {
    state.manualWheelSpecs = Object.fromEntries(
      Object.entries(wheelSpecFields).map(([key, id]) => [key, get(id).value])
    );
  }
  const specs = product?.wheel ?? state.manualWheelSpecs;
  for (const [key, id] of Object.entries(wheelSpecFields)) get(id).value = specs[key] ?? "";
  picker.dataset.previousProduct = picker.value;
  const info = get("wheel-product-info");
  info.innerHTML = product ? wheelProductInfo(product) : "";
  info.hidden = !product;
}
