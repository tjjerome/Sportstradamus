# UI checklist

The owner's ten-part UI checklist (P0 to P9) is reproduced unchanged in the second half of this
file. The first half says how each part reads for this repo's two interfaces, the Streamlit
dashboard and the click CLI. `DESIGN.md` outranks the checklist wherever they meet: its FIXED
tokens, the constellation grammar and the prophecy voice are deliberate.

## The default split: fix function, defer look

**Land**, each with a test: a broken or dead control; a status, count, badge or timestamp that
does not come from real state; a missing empty or error state; an error shown as a raw exception;
an accessibility defect; a breach of a `DESIGN.md` FIXED rule; dead CSS, assets and components;
duplicated styling folded into its one home when no pixel changes.

**Defer**, with the page, the element, the proposed change and a screenshot: anything that
changes how a designed page or component looks or is laid out. Spacing, sizing, density,
hierarchy, column widths, truncation, copy tone, a colour whose value differs from its token,
adding or removing a visual element.

Ask the owner whether this default still holds before starting (`SKILL.md`, questions).

## How each part reads for the dashboard

- **P0** lands in full. Capture every page on three trees first: real data, the documented stubs
  with no snapshots, and nothing at all. The production cases behind "empty state" are a day with
  no offers, a league out of season, a snapshot not yet written and a half-written file. Handle
  them at the page or loader boundary with the page's existing empty-state pattern, not with
  guards through the helpers. A destructive action (clear slip, lock in, save an override) cannot
  fire twice from a double click and says when it has run.
- **P1, P5** land only where an element is false or dead (a badge with no state, a placeholder, a
  label that names the wrong thing). Wording on designed copy is deferred.
- **P2, P4** are look: record with screenshots, land nothing. `DESIGN.md` §6 already bans most of
  P4's list; a real breach of §6 or of a FIXED token is a defect and lands.
- **P3, P8** land when the pixels do not change: a literal equal to a token replaced by the
  token, a duplicated block folded into `theme.py`, CSS whose selector nothing produces (prove
  it: grep the Python that writes classes, the JS components, the `st-key-` names in use).
- **P6, P7** land: accessible names (a collapsed Streamlit label still needs real text; custom
  HTML needs `aria-label`, a role and keyboard operation), visible focus, nothing hover-only,
  colour never the only signal, `prefers-reduced-motion` honoured in CSS and in each JS
  component, no page-level horizontal scroll, state kept across a rerun. Contrast is computed
  from the tokens in `tests/golden/test_design_tokens.py`; a failing pair is a question for the
  owner, because the tokens are FIXED.
- **P9**: `AppTest` tests for the money loop and for every fix join the default suite. Browser
  checks (screenshots, keyboard walk, zoom, widths, reduced motion) run from this skill on the dev
  box and never enter CI. The boxes only a person can tick (representative users and human design
  review here, the domain expert's read in P5) go to the owner by name.

## How each part reads for the CLI

- **P0**: an option accepted and ignored is removed, both ends, and the help snapshots
  regenerated (`REGENERATE_SNAPSHOTS=1 poetry run pytest tests/golden/test_cli_help.py`). A
  printed status or count comes from real state. A command that deletes or overwrites has
  `--dry-run` or `--yes`, never a bare prompt on a path cron runs. A bad argument is a
  `click.UsageError` or `click.BadParameter` that says what to pass. A failure exits non-zero.
- **P1, P5**: help says what the command does and writes, in plain text, and matches the code.
- **P2, P3, P8**: one spelling per option across commands. A rename of a flag a cron job or a doc
  recipe uses is deferred; a rename of a flag nothing calls lands with the docs in the same
  commit. Long loops show `tqdm`.
- **P4** does not apply.
- **P6**: colour is never the only signal; output is clean when piped.
- **P7**: a missing input, an empty tree or no games today is one plain line, caught at the
  command with the specific exception.
- **P9**: every fix has a `CliRunner` test that fails before it.
- A cron command's exit code, output and flags are a contract with `scripts/run_job.sh` and the
  job log. Say so in the ledger whenever one changes.

---

## P0 — Broken and Misleading Functionality

- [ ] Remove or implement nonfunctional interface elements.
      Examples: dead buttons, fake search bars, unusable filters,
      placeholder navigation, nonfunctional settings.

- [ ] Remove fabricated or hardcoded information presented as real.
      Examples: fake statistics, simulated telemetry, placeholder
      charts, fabricated testimonials, hardcoded health indicators.

- [ ] Verify that status indicators reflect actual system state.
      Examples: connection status, operation progress, save status,
      online/offline indicators, warning conditions.

- [ ] Implement realistic interface states.
      Examples: loading, empty, error, disconnected, disabled,
      partial data, permission denied, successful completion.

- [ ] Provide meaningful feedback for user actions.
      Examples: save confirmation, actionable error messages,
      progress indicators, validation feedback.

- [ ] Prevent accidental destructive actions.
      Examples: unintended deletion, overwriting configurations,
      losing unsaved changes, duplicate submissions.


## P1 — Remove Unnecessary UI Elements

- [ ] Remove decorative badges and pills.
      Examples: "PRO", "WORKSPACE", "FEATURED", "NEW EXPERIENCE"
      when they communicate no useful information.

- [ ] Remove redundant headings and section labels.
      Example: "SYSTEM OVERVIEW" above "System Overview"
      followed by "An overview of your system."

- [ ] Remove explanatory text that states the obvious.
      Example: "Manage your settings using the settings below."

- [ ] Remove unnecessary icons.
      Examples: icons beside every heading, label, button,
      statistic, and paragraph.

- [ ] Remove decorative numbering.
      Examples: 01, 02, 03 on unrelated sections that do not
      represent ordered steps.

- [ ] Remove meaningless visual indicators.
      Examples: pulsing dots, colored circles, decorative
      progress bars, status badges unrelated to actual state.

- [ ] Eliminate duplicated information and controls.
      Examples: the same connection status in four locations,
      duplicate navigation, repeated dashboard metrics.

- [ ] Remove unnecessary features invented during development.
      Examples: activity feeds, notification centers, analytics,
      welcome screens, and dashboards nobody requested.

- [ ] Remove unnecessary containers.
      Examples: cards around individual labels, cards inside
      cards, borders around every section.

- [ ] Question every remaining interface element.
      Does it communicate necessary information, enable an
      action, improve navigation, or serve a defined visual
      purpose? If not, remove it.


## P2 — Layout, Information Hierarchy, and Workflow

- [ ] Design each screen around its primary user task.
      Do not prioritize a visually impressive screenshot over
      the actual work performed on that screen.

- [ ] Establish an obvious visual hierarchy.
      Primary actions and important information should stand out.
      Secondary content should not compete for equal attention.

- [ ] Group related controls and information logically.
      Do not separate related elements merely to fill a grid.

- [ ] Replace unjustified card grids with appropriate layouts.
      Examples: tables, lists, toolbars, forms, split panes,
      property inspectors, and ordinary document flow.

- [ ] Eliminate excessive whitespace in productivity interfaces.
      Examples: giant headers, 32px padding on every container,
      large cards containing a single number.

- [ ] Avoid excessive information density where scanning matters.
      Use whitespace to distinguish groups, not arbitrarily.

- [ ] Prioritize frequently used controls.
      Do not bury routine actions behind menus, dialogs, tabs,
      or multiple levels of navigation.

- [ ] Reduce unnecessary interaction steps.
      Examples: redundant confirmation screens, excessive
      modals, separate pages for simple configuration tasks.

- [ ] Use tables for structured, comparable information.
      Do not represent dozens of similar records as giant cards.

- [ ] Ensure charts serve a real analytical purpose.
      Remove decorative graphs and irrelevant statistics.
      Include meaningful axes, units, legends, and time ranges.

- [ ] Make appropriate use of available screen real estate.
      Ensure applications work on large monitors without
      excessive dead space or unnecessary scrolling.

- [ ] Eliminate marketing-page conventions from working GUIs.
      Examples: hero sections, welcome banners, promotional
      copy, giant titles, and decorative feature descriptions.


## P3 — Visual Consistency and Design System

- [ ] Establish a shared design system.
      Define reusable typography, spacing, colors, borders,
      radii, shadows, icons, and component styles.

- [ ] Standardize spacing.
      Replace arbitrary margins and padding with a consistent
      spacing scale, such as 4, 8, 12, 16, 24, and 32px.

- [ ] Standardize typography.
      Define consistent styles for page titles, section titles,
      body text, labels, captions, and numerical data.

- [ ] Standardize button hierarchy.
      Define primary, secondary, tertiary, and destructive
      actions. Avoid unrelated button styles across pages.

- [ ] Standardize form controls.
      Inputs, dropdowns, checkboxes, switches, and sliders
      should use consistent sizes, alignment, and behavior.

- [ ] Standardize border radii.
      Avoid arbitrary combinations of square, rounded,
      heavily rounded, and pill-shaped components.

- [ ] Standardize iconography.
      Use a coherent icon family with consistent stroke weight,
      size, meaning, and alignment.

- [ ] Establish semantic color roles.
      Define colors for interactive elements, selection,
      errors, warnings, success, and neutral information.

- [ ] Standardize terminology.
      Do not call the same entity a "device", "node", "unit",
      and "asset" in different parts of the application.

- [ ] Consolidate repeated UI implementations.
      Replace independently styled copies of the same component
      with shared components.

- [ ] Ensure related pages follow consistent layout conventions.
      Navigation, titles, toolbars, forms, and action placement
      should remain predictable.


## P4 — Eliminate Generic AI Aesthetic Patterns

- [ ] Remove gratuitous gradients.
      Especially default blue-purple, purple-pink, and
      multicolor gradient backgrounds and text.

- [ ] Remove unnecessary glassmorphism.
      Avoid translucent panels, frosted backgrounds, and
      backdrop blur unless deliberately justified.

- [ ] Remove excessive shadows and glowing borders.
      Use elevation and contrast only when they communicate
      meaningful layering or emphasis.

- [ ] Remove excessive rounding.
      Not every button, input, panel, tab, and label needs
      to look like a pill.

- [ ] Remove rainbow-colored dashboard components.
      Avoid assigning arbitrary pastel colors to each
      statistic, category, or icon.

- [ ] Remove decorative colored panel borders.
      Especially repeated vertical accent stripes that do not
      communicate a status or meaningful classification.

- [ ] Replace generic AI dashboard templates.
      Reconsider oversized metric cards followed by meaningless
      charts, activity feeds, and quick-action grids.

- [ ] Replace repetitive symmetric layouts.
      Do not force unrelated content into three-column grids
      or bento boxes merely for visual symmetry.

- [ ] Remove gratuitous visual embellishments.
      Examples: sparkles, floating shapes, background grids,
      glowing orbs, decorative dots, and gradient blobs.

- [ ] Eliminate unnecessary all-caps eyebrow headings.
      Keep them only when they support meaningful categorization.

- [ ] Choose typography intentionally.
      Do not blindly accept default fonts or fashionable
      alternatives. Prioritize readability and product identity.

- [ ] Establish a cohesive visual identity appropriate to
      the application's domain and target users.
      Avoid making every application resemble a generic
      SaaS startup landing page.


## P5 — Copy, Imagery, and Content

- [ ] Remove generic AI marketing language.
      Examples: "Seamlessly integrate", "Unlock the power of",
      "Elevate your workflow", "Effortlessly manage",
      "Welcome to the future of".

- [ ] Rewrite labels to be concise and specific.
      Example: "Save Configuration" instead of
      "Apply Your Personalized Settings".

- [ ] Remove unnecessary subtitles and introductory paragraphs.
      The user does not need an introduction to every page.

- [ ] Remove excessive enthusiasm and conversational filler.
      Examples: "You're all set!", "Amazing!", "Let's dive in!"
      where simple operational feedback is more appropriate.

- [ ] Replace vague button labels.
      Examples: "Delete File" rather than "Confirm";
      "Export CSV" rather than "Get Started".

- [ ] Rewrite generic error messages.
      Explain what failed and what the user can do about it.

- [ ] Remove generic, irrelevant stock or AI-generated imagery.
      Examples: abstract 3D shapes, futuristic illustrations,
      fake employee photos, unrelated technology imagery.

- [ ] Use actual product screenshots and domain-specific visuals
      when demonstrating functionality.

- [ ] Remove remaining placeholder content.
      Examples: lorem ipsum, example records in production,
      fake company logos, and placeholder profile pictures.

- [ ] Verify terminology, numerical precision, units, and
      technical descriptions with a domain expert.


## P6 — Interaction and Accessibility

- [ ] Remove gratuitous animations.
      Examples: bouncing buttons, floating panels, animated
      gradients, staggered reveals, constant pulsing effects.

- [ ] Remove hover effects that move or resize elements.
      Interactive targets should remain spatially stable.

- [ ] Preserve native scrolling and navigation behavior.
      Avoid scroll hijacking and unnecessary custom scroll
      implementations.

- [ ] Ensure clickable elements are clearly recognizable.
      Noninteractive elements should not appear clickable.

- [ ] Use conventional interaction patterns.
      Avoid reinventing familiar dropdowns, dialogs, menus,
      checkboxes, and other standard controls.

- [ ] Ensure complete keyboard navigation.
      Verify logical tab order, keyboard shortcuts where
      appropriate, and accessible dialog interactions.

- [ ] Verify visible keyboard focus.
      Focus indicators must not be removed or hidden.

- [ ] Verify color contrast against WCAG 2.2 AA where applicable.
      Target at least 4.5:1 for normal text, 3:1 for large text,
      and 3:1 for relevant non-text UI components.

- [ ] Do not communicate meaning through color alone.
      Supplement color-coded states with labels, shapes,
      or meaningful icons.

- [ ] Ensure controls have accessible names and labels.
      Do not rely exclusively on placeholder text or tooltips.

- [ ] Verify control target sizes.
      Ensure touch controls are sufficiently large and spaced.
      For web apps, check WCAG 2.2 minimum target-size criteria
      and applicable exceptions.

- [ ] Ensure essential functionality is not hover-only.
      Support keyboard, mouse, and touch where applicable.

- [ ] Respect reduced-motion preferences.

- [ ] Ensure browser or OS zoom does not break the layout.


## P7 — Robust Layout and Real-World Data

- [ ] Test with realistic amounts of data.
      Examples: zero records, one record, thousands of records,
      unusual values, and missing fields.

- [ ] Test long and short content.
      Examples: long filenames, usernames, error messages,
      device names, labels, and translated text.

- [ ] Eliminate brittle fixed-size layouts.
      Verify resizing, wrapping, overflow, and truncation.

- [ ] Eliminate unintended horizontal scrolling.

- [ ] Verify small and large window sizes.
      Test supported desktop resolutions and mobile layouts
      where applicable.

- [ ] Verify overlays and menus near window boundaries.
      Tooltips, dropdowns, and popovers must not be clipped.

- [ ] Ensure loading and updates do not cause unnecessary
      layout shifts, flashing, or loss of input focus.

- [ ] Verify light and dark themes if both are supported.
      Check contrast, borders, icons, charts, and disabled states.

- [ ] Preserve relevant user state during navigation and updates.
      Examples: filters, selections, scroll position, expanded
      sections, and active configuration.


## P8 — Implementation Cleanup

- [ ] Consolidate duplicated styling and design tokens.
      Replace scattered hardcoded values with shared definitions.

- [ ] Remove unused CSS, fonts, images, animations, and components.

- [ ] Remove unnecessary UI dependencies.
      Do not import an entire animation or component library
      to implement a trivial interaction.

- [ ] Remove excessive component nesting and wrapper elements.

- [ ] Prefer native controls and established UI primitives
      over fragile custom implementations.

- [ ] Ensure stateful components have a reliable source of truth.

- [ ] Identify rendering and performance problems.
      Examples: unnecessary rerenders, expensive animations,
      oversized images, and excessive background polling.


## P9 — Final Testing and Review

- [ ] Walk through every primary user workflow from start to finish.

- [ ] Test every interactive element and supported application state.

- [ ] Perform a side-by-side visual consistency review of all pages.

- [ ] Conduct manual keyboard and accessibility testing.
      Automated accessibility checks alone are insufficient.

- [ ] Test with representative users who did not build the GUI.

- [ ] Verify that the interface remains usable with realistic
      data, slow responses, failures, and repeated operations.

- [ ] Add automated interaction tests for critical workflows.

- [ ] Add visual regression tests for important layouts
      and shared components.

- [ ] Integrate relevant frontend tests, accessibility checks,
      and regression checks into CI.

- [ ] Require human design review for significant new pages,
      components, or changes to the design system.
