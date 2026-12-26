import { cx } from '@/lib/format'
import { ChevronDown } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'

interface FieldFrameProps {
    id: string
    label: string
    required?: boolean
    help?: string
    error?: string
    className?: string
    children: ReactNode
    labelAs?: 'label' | 'div'
}

export function FieldFrame({
    id,
    label,
    required = false,
    help,
    error,
    className,
    children,
    labelAs = 'label'
}: FieldFrameProps) {
    const LabelTag = labelAs
    return (
        <div className={cx('min-w-0', className)}>
            <LabelTag
                htmlFor={labelAs === 'label' ? id : undefined}
                id={`${id}-label`}
                className="field-label"
            >
                <span>{label}</span>
                {required ? (
                    <span className="field-required" aria-hidden="true">
                        *
                    </span>
                ) : null}
            </LabelTag>
            {children}
            {error ? (
                <p id={`${id}-error`} className="field-error" role="alert">
                    {error}
                </p>
            ) : null}
            {help ? (
                <p id={`${id}-help`} className="field-help">
                    {help}
                </p>
            ) : null}
        </div>
    )
}

function describedBy(id: string, error?: string, help?: string): string | undefined {
    if (error) return `${id}-error`
    if (help) return `${id}-help`
    return undefined
}

interface TextFieldProps {
    id: string
    label: string
    value: string
    onChange: (value: string) => void
    placeholder?: string
    help?: string
    error?: string
    required?: boolean
    mono?: boolean
    disabled?: boolean
    className?: string
    maxLength?: number
    autoComplete?: string
    type?: 'text' | 'password'
}

export function TextField({
    id,
    label,
    value,
    onChange,
    placeholder,
    help,
    error,
    required,
    mono = false,
    disabled = false,
    className,
    maxLength,
    autoComplete,
    type = 'text'
}: TextFieldProps) {
    return (
        <FieldFrame
            id={id}
            label={label}
            required={required}
            help={help}
            error={error}
            className={className}
        >
            <input
                id={id}
                type={type}
                className={cx('field-input', mono && 'font-mono text-[0.8125rem]')}
                value={value}
                onChange={(event) => onChange(event.target.value)}
                placeholder={placeholder}
                disabled={disabled}
                maxLength={maxLength}
                autoComplete={autoComplete}
                aria-invalid={error ? true : undefined}
                aria-describedby={describedBy(id, error, help)}
            />
        </FieldFrame>
    )
}

export function TextAreaField({
    id,
    label,
    value,
    onChange,
    placeholder,
    help,
    error,
    required,
    mono = false,
    disabled = false,
    className,
    rows
}: TextFieldProps & { rows?: number }) {
    return (
        <FieldFrame
            id={id}
            label={label}
            required={required}
            help={help}
            error={error}
            className={className}
        >
            <textarea
                id={id}
                className={cx('field-input', mono && 'font-mono text-[0.8125rem]')}
                value={value}
                onChange={(event) => onChange(event.target.value)}
                placeholder={placeholder}
                disabled={disabled}
                rows={rows}
                spellCheck={!mono}
                aria-invalid={error ? true : undefined}
                aria-describedby={describedBy(id, error, help)}
            />
        </FieldFrame>
    )
}

export interface SelectOption {
    value: string
    label: string
    disabled?: boolean
}

interface SelectFieldProps {
    id: string
    label: string
    value: string
    onChange: (value: string) => void
    options: SelectOption[]
    placeholder?: string
    help?: string
    error?: string
    required?: boolean
    disabled?: boolean
    className?: string
}

export function SelectField({
    id,
    label,
    value,
    onChange,
    options,
    placeholder,
    help,
    error,
    required,
    disabled = false,
    className
}: SelectFieldProps) {
    return (
        <FieldFrame
            id={id}
            label={label}
            required={required}
            help={help}
            error={error}
            className={className}
        >
            <div className="relative">
                <select
                    id={id}
                    className="field-input"
                    value={value}
                    onChange={(event) => onChange(event.target.value)}
                    disabled={disabled}
                    aria-invalid={error ? true : undefined}
                    aria-describedby={describedBy(id, error, help)}
                >
                    {placeholder !== undefined ? (
                        <option value="" disabled>
                            {placeholder}
                        </option>
                    ) : null}
                    {options.map((option) => (
                        <option key={option.value} value={option.value} disabled={option.disabled}>
                            {option.label}
                        </option>
                    ))}
                </select>
                <ChevronDown
                    className="pointer-events-none absolute top-1/2 right-3 size-4 -translate-y-1/2 text-muted-foreground"
                    aria-hidden="true"
                />
            </div>
        </FieldFrame>
    )
}

interface NumericFieldProps {
    id: string
    label: string
    value: number | null
    onChange: (value: number | null) => void
    integer?: boolean
    min?: number
    max?: number
    placeholder?: string
    help?: string
    error?: string
    required?: boolean
    disabled?: boolean
    className?: string
}

export function NumericField({
    id,
    label,
    value,
    onChange,
    integer = false,
    min,
    max,
    placeholder,
    help,
    error,
    required,
    disabled = false,
    className
}: NumericFieldProps) {
    const [draft, setDraft] = useState(value === null ? '' : String(value))

    useEffect(() => {
        setDraft((current) => {
            const trimmed = current.trim()
            if (trimmed === '' && value === null) return current
            const parsed = Number(trimmed)
            if (trimmed !== '' && Number.isFinite(parsed) && parsed === value) return current
            return value === null ? '' : String(value)
        })
    }, [value])

    const commitDraft = (next: string) => {
        setDraft(next)
        const trimmed = next.trim()
        if (trimmed === '') {
            onChange(null)
            return
        }
        const parsed = Number(trimmed)
        if (!Number.isFinite(parsed)) return
        if (integer && !Number.isInteger(parsed)) return
        onChange(parsed)
    }

    const handleBlur = () => {
        const trimmed = draft.trim()
        const parsed = Number(trimmed)
        const valid =
            trimmed !== '' && Number.isFinite(parsed) && (!integer || Number.isInteger(parsed))
        if (!valid) setDraft(value === null ? '' : String(value))
    }

    return (
        <FieldFrame
            id={id}
            label={label}
            required={required}
            help={help}
            error={error}
            className={className}
        >
            <input
                id={id}
                type="text"
                inputMode={integer ? 'numeric' : 'decimal'}
                className="field-input tabular"
                value={draft}
                onChange={(event) => commitDraft(event.target.value)}
                onBlur={handleBlur}
                placeholder={placeholder}
                disabled={disabled}
                aria-invalid={error ? true : undefined}
                aria-describedby={describedBy(id, error, help)}
                data-min={min}
                data-max={max}
            />
        </FieldFrame>
    )
}

interface SwitchFieldProps {
    id: string
    label: string
    checked: boolean
    onChange: (checked: boolean) => void
    help?: string
    error?: string
    disabled?: boolean
    className?: string
}

export function SwitchField({
    id,
    label,
    checked,
    onChange,
    help,
    error,
    disabled = false,
    className
}: SwitchFieldProps) {
    return (
        <div className={cx('flex items-start justify-between gap-4', className)}>
            <div className="min-w-0">
                <p id={`${id}-label`} className="text-[0.8125rem] leading-[1.5] font-medium">
                    {label}
                </p>
                {error ? (
                    <p id={`${id}-error`} className="field-error" role="alert">
                        {error}
                    </p>
                ) : null}
                {help ? (
                    <p id={`${id}-help`} className="field-help">
                        {help}
                    </p>
                ) : null}
            </div>
            <button
                id={id}
                type="button"
                role="switch"
                aria-checked={checked}
                aria-labelledby={`${id}-label`}
                aria-describedby={describedBy(id, error, help)}
                className="switch mt-1"
                onClick={() => onChange(!checked)}
                disabled={disabled}
            />
        </div>
    )
}

export interface SegmentedOption {
    value: string
    label: string
    disabled?: boolean
    title?: string
}

interface SegmentedFieldProps {
    id: string
    label: string
    value: string
    options: SegmentedOption[]
    onChange: (value: string) => void
    help?: string
    error?: string
    required?: boolean
    className?: string
}

export function SegmentedField({
    id,
    label,
    value,
    options,
    onChange,
    help,
    error,
    required,
    className
}: SegmentedFieldProps) {
    return (
        <div className={cx('min-w-0', className)}>
            <p id={`${id}-label`} className="field-label">
                <span>{label}</span>
                {required ? (
                    <span className="field-required" aria-hidden="true">
                        *
                    </span>
                ) : null}
            </p>
            <div className="segmented" role="group" aria-labelledby={`${id}-label`}>
                {options.map((option) => (
                    <button
                        key={option.value}
                        type="button"
                        aria-pressed={value === option.value}
                        disabled={option.disabled}
                        title={option.title}
                        onClick={() => onChange(option.value)}
                    >
                        {option.label}
                    </button>
                ))}
            </div>
            {error ? (
                <p id={`${id}-error`} className="field-error" role="alert">
                    {error}
                </p>
            ) : null}
            {help ? (
                <p id={`${id}-help`} className="field-help">
                    {help}
                </p>
            ) : null}
        </div>
    )
}
